"""Replay the saved 784-100-100-10 cumulative-IF benchmark with backward CROWN.

Recorded budgets use the two historical CLEB reports; budget three reuses the
budget-two cohort and default timeout without inheriting its oracle verdicts.
Every-node BC-IBP, BC-IBP-then-CROWN and standalone CROWN use the same DFS.
The default large-fan-in relaxation fits direct IF firing-time planes by LP
and certifies them over the whole integer input box with exact separation.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Sequence

import numpy as np

from snnverify.datasets.loaders import load_mnist
from snnverify.models.if_numpy import forward
from snnverify.paths import PROJECT_ROOT
from snnverify.verification.if_affine import IFAffineRelaxation, IFLPFailure, IFTimeDomain, IFTimeNorm
from snnverify.verification.if_bnb import IFBranchMethod, IFBranchProgress, IFBranchResult, verify_if_branch_and_bound
from snnverify.verification.if_config import CFG
from snnverify.verification.protocol import LIFVerdict


@dataclass(frozen=True)
class HistoricalCase:
    sample: int
    budget: int
    prediction: int
    label: int
    oracle: LIFVerdict
    timeout: float
    reference_budget: int


def historical_cases(paths: list[Path]) -> list[HistoricalCase]:
    cases = []
    for path in paths:
        payload: object = json.loads(path.read_bytes())
        if not isinstance(payload, dict):
            raise ValueError("historical report must be an object")
        config, rows = payload.get("config"), payload.get("rows")
        if not isinstance(config, dict) or not isinstance(rows, list):
            raise ValueError("invalid historical report")
        if (config.get("hidden") != [100, 100] or config.get("tmax") != 4
                or config.get("seed") != 42 or config.get("split") != "test"):
            raise ValueError("historical report does not describe the matched MNIST experiment")
        budget, timeout = config.get("delta"), config.get("oracle_timeout")
        if not isinstance(budget, int) or not isinstance(timeout, (int, float)):
            raise ValueError("invalid historical budget or timeout")
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("invalid historical sample")
            sample, prediction, label, oracle = row.get("idx"), row.get("pred"), row.get("true"), row.get("oracle")
            if (not isinstance(sample, int) or not isinstance(prediction, int)
                    or not isinstance(label, int) or not isinstance(oracle, str)):
                raise ValueError("invalid historical sample fields")
            cases.append(HistoricalCase(sample, budget, prediction, label, LIFVerdict(oracle), float(timeout), budget))
    return cases


def matched_cases(budgets: Sequence[int], reference_directory: Path) -> tuple[list[HistoricalCase], list[Path]]:
    """Keep recorded cohorts; never transfer an oracle to a different budget."""
    if not budgets or any(budget not in (1, 2, 3) for budget in budgets):
        raise ValueError("matched MNIST budgets must be one, two or three")
    sources = [reference_directory / f"cleb_bench_784_100_100_10_d{budget}.json"
               for budget in dict.fromkeys(min(budget, 2) for budget in budgets)]
    recorded = historical_cases(sources)
    cases = [replace(case, budget=budget,
                     oracle=case.oracle if budget == case.budget else LIFVerdict.UNKNOWN)
             for budget in dict.fromkeys(budgets)
             for case in recorded if case.budget == min(budget, 2)]
    return cases, sources


def budget_one_oracle(config: CFG, weights: list[np.ndarray], image: np.ndarray, prediction: int) -> dict[str, object]:
    """Independent full enumeration; no filters and no certificate pruning."""
    started = time.perf_counter()
    candidates = 1
    witness: list[int] | None = None
    witness_prediction: int | None = None
    work = image.copy()
    for index, origin in enumerate(image.ravel()):
        for value in (int(origin) - 1, int(origin) + 1):
            if not 0 <= value < config.num_steps:
                continue
            work.flat[index] = value
            actual = forward(config, weights, work)
            candidates += 1
            if actual != prediction and witness is None:
                witness, witness_prediction = work.ravel().tolist(), actual
            work.flat[index] = origin
    return {"verdict": LIFVerdict.ROBUST if witness is None else LIFVerdict.NOT_ROBUST,
            "candidates": candidates, "seconds": time.perf_counter() - started,
            "witness": witness, "witness_prediction": witness_prediction}


def result_payload(result: IFBranchResult) -> dict[str, object]:
    return {
        "method": result.method, "verdict": result.verdict, "prediction": result.prediction,
        "seconds": result.seconds, "nodes": result.nodes, "branches": result.branches,
        "max_depth": result.max_depth, "root_certified": result.verdict is LIFVerdict.ROBUST and result.nodes == 1,
        "bc_ibp_calls": result.bc_ibp_calls, "bc_ibp_split_calls": result.bc_ibp_split_calls,
        "bc_ibp_prunes": result.bc_ibp_prunes, "bc_ibp_seconds": result.bc_ibp_seconds,
        "ibp_calls": result.ibp_calls, "ibp_prunes": result.ibp_prunes, "ibp_seconds": result.ibp_seconds,
        "crown_calls": result.crown_calls, "crown_prunes": result.crown_prunes,
        "crown_seconds": result.crown_seconds,
        "crown_nonroot_prunes": sum(count for depth, count in result.crown_prunes_by_depth.items() if depth > 0),
        "crown_calls_by_depth": result.crown_calls_by_depth, "crown_prunes_by_depth": result.crown_prunes_by_depth,
        "exact_forwards": result.exact_forwards,
        "witness": list(result.witness) if result.witness is not None else None,
        "witness_prediction": result.witness_prediction,
        "lp_statistics": asdict(result.lp_statistics) if result.lp_statistics is not None else None,
        "smt_statistics": asdict(result.smt_statistics) if result.smt_statistics is not None else None,
        "smt_last_progress": asdict(result.smt_last_progress) if result.smt_last_progress is not None else None,
        "error": result.error,
    }


def optimizer_statistic(row: dict[str, object], relaxation: IFAffineRelaxation, name: str) -> int | float:
    if relaxation is IFAffineRelaxation.DIRECT_LP:
        statistics = row.get("lp_statistics")
    elif relaxation is IFAffineRelaxation.DIRECT_SMT:
        statistics = row.get("smt_statistics")
    else:
        raise ValueError("analytical bounds have no optimizer statistics")
    if statistics is None:
        return 0
    if not isinstance(statistics, dict) or not isinstance(statistics.get(name), (int, float)):
        raise ValueError("invalid direct IF optimizer statistics")
    return statistics[name]


def aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    result = []
    for budget in sorted({int(str(row["budget"])) for row in rows}):
        for method in IFBranchMethod:
            selected = [row for row in rows if row["budget"] == budget and row["method"] == method]
            if not selected:
                continue
            result.append({
                "budget": budget, "method": method, "cases": len(selected),
                **{verdict.value: sum(row["verdict"] == verdict for row in selected)
                   for verdict in (LIFVerdict.ROBUST, LIFVerdict.NOT_ROBUST, LIFVerdict.TIMEOUT, LIFVerdict.ERROR)},
                "root_certified": sum(bool(row["root_certified"]) for row in selected),
                **{key: sum(int(str(row[key])) for row in selected)
                   for key in ("nodes", "crown_calls", "crown_prunes", "crown_nonroot_prunes")},
                **{key: sum(float(str(row[key])) for row in selected)
                   for key in ("seconds", "crown_seconds", "bc_ibp_seconds")},
                **{key: sum(int(str(row.get(key, 0))) for row in selected)
                   for key in ("ibp_calls", "ibp_prunes")},
                "ibp_seconds": sum(float(str(row.get("ibp_seconds", 0))) for row in selected),
                **{output: sum(optimizer_statistic(row, IFAffineRelaxation.DIRECT_LP, source) for row in selected)
                   for output, source in {
                       "lp_solves": "lp_solves", "lp_separation_checks": "separation_checks",
                       "lp_added_constraints": "added_constraints", "lp_cache_hits": "cache_hits",
                       "lp_fit_seconds": "lp_seconds", "lp_check_seconds": "separation_seconds",
                   }.items()},
                **{output: sum(optimizer_statistic(row, IFAffineRelaxation.DIRECT_SMT, source) for row in selected)
                   for output, source in {
                       "smt_solver_checks": "solver_checks", "smt_qe_calls": "qe_calls",
                       "smt_constant_optima": "constant_optima", "smt_qe_seconds": "qe_seconds",
                       "smt_optimization_seconds": "optimization_seconds", "smt_validation_seconds": "validation_seconds",
                   }.items()},
            })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/if_affine_mnist_float64_replay")
    parser.add_argument("--sample-ids", type=int, nargs="+")
    parser.add_argument("--budgets", type=int, nargs="+", choices=(1, 2, 3), default=[1, 2])
    parser.add_argument("--norm", choices=[norm.value for norm in IFTimeNorm], default=IFTimeNorm.L1.value)
    parser.add_argument("--relaxation", choices=(IFAffineRelaxation.DIRECT_LP.value, IFAffineRelaxation.DIRECT_SMT.value,
                                               IFAffineRelaxation.TIME_GRID.value),
                        default=IFAffineRelaxation.DIRECT_LP.value)
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--timeout", type=float, help="override the historical per-budget timeouts")
    limits.add_argument("--no-timeout", action="store_true", help="search to completion without a time limit")
    parser.add_argument("--methods", nargs="+", choices=[method.value for method in IFBranchMethod],
                        help="interval methods must match --norm; default: interval and interval+CROWN")
    args = parser.parse_args()
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("timeout must be positive and finite")
    norm = IFTimeNorm(args.norm)
    methods = (tuple(IFBranchMethod(value) for value in args.methods)
               if args.methods else IFBranchMethod.for_norm(norm)[:2])
    if any(method not in IFBranchMethod.for_norm(norm) for method in methods):
        parser.error("interval methods do not match --norm")
    relaxation = IFAffineRelaxation(args.relaxation)
    cases, sources = matched_cases(args.budgets, PROJECT_ROOT / "results/bench")
    if norm is IFTimeNorm.LINF:
        cases = [replace(case, oracle=LIFVerdict.UNKNOWN) for case in cases]
    if args.sample_ids:
        cases = [case for case in cases if case.sample in args.sample_ids]
    if not cases:
        parser.error("no recorded sample matches the request")
    model_directory = PROJECT_ROOT / "models/if/5_784_100_100_10"
    files = [model_directory / f"weights_{index}.npy" for index in range(3)]
    weights = [np.load(path) for path in files]
    if (model_directory / "threshold.txt").read_text().strip() != "100":
        raise ValueError("historical IF threshold differs from the verifier")
    config = CFG(log_name="mnist_crown_audit", subtype="mnist", load_data_func=load_mnist,
                 n_layer_neurons=(784, 100, 100, 10),
                 layer_shapes=((28, 28), (100, 1), (100, 1), (10, 1)), num_steps=5)
    print("Loading the canonical MNIST test inputs", flush=True)
    _, _, images, labels = load_mnist(config)
    run_config = {
        "architecture": [784, 100, 100, 10], "steps": 5, "threshold": 100,
        "norm": norm,
        "relaxation": relaxation,
        "local_bound_construction": ("LP on direct integer IF firing time; exact graph separation; no heuristic fallback"
                                     if relaxation is IFAffineRelaxation.DIRECT_LP else
                                     "SMT quantifier elimination and exact free-coefficient optimization; independent validity and optimality checks"
                                     if relaxation is IFAffineRelaxation.DIRECT_SMT else
                                     "analytical time-grid arrival/crossing/OR relaxation"),
        "lp_solver": ("HiGHS interior-point (scipy.optimize.linprog highs-ipm)"
                      if relaxation is IFAffineRelaxation.DIRECT_LP else None),
        "smt_solver": ("Z3 midpoint optimality certificates; qe2, Optimize, independent Solver checks"
                       if relaxation is IFAffineRelaxation.DIRECT_SMT else None),
        "solver_versions": {"scipy": version("scipy"), "z3-solver": version("z3-solver")},
        "intermediate_intervals_by_method": {
            method.value: ("CROWN unit back-substitution; no BC-IBP calls or intervals"
                           if method is IFBranchMethod.CROWN else
                           "independent input intervals; no budget allocation or directional splits"
                           if norm is IFTimeNorm.LINF else
                           "BC-IBP union over all directional budget splits at the current node"
                           if method is IFBranchMethod.BC_IBP_CROWN else "BC-IBP interval propagation")
            for method in methods
        },
        "arithmetic": ("float64 LP and batched CROWN; exact integer separation certifies local planes"
                       if relaxation is IFAffineRelaxation.DIRECT_LP else
                       "exact rational SMT optima; outward float64 conversion and batched CROWN"
                       if relaxation is IFAffineRelaxation.DIRECT_SMT else
                       "float64 batched local planes and CROWN specifications; outward error guards"),
        "roundoff_guard": True,
        "branching": "same input-coordinate DFS; selected certificates at every node",
        "timeouts": {f"d{case.budget}": None if args.no_timeout else
                     args.timeout if args.timeout is not None else case.timeout for case in cases},
        "timeout_policy": ("no time limit; complete the search" if args.no_timeout else
                           "node, local-fit and backward-substitution checkpoints; one in-flight kernel can overrun"),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "threads": {name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        "samples": [{"sample": case.sample, "budget": case.budget, "reference_budget": case.reference_budget}
                    for case in cases],
        "cohort_policy": "recorded sample IDs only; historical verdicts apply only to their original L1 budget",
        "methods": list(methods),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "weight_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        "reference_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        "source_sha256": {name: hashlib.sha256((PROJECT_ROOT / "code/snnverify/verification" / name).read_bytes()).hexdigest()
                          for name in ("if_affine.py", "if_smt.py", "if_bnb.py", "if_bounds.py")},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / "summary.json"
    rows: list[dict[str, object]] = []
    oracles: dict[str, dict[str, object]] = {}
    if output.exists():
        saved: object = json.loads(output.read_bytes())
        if not isinstance(saved, dict) or saved.get("config") != json.loads(json.dumps(run_config)):
            raise ValueError("saved run configuration differs; use another output directory")
        saved_rows, saved_oracles = saved.get("rows"), saved.get("budget_one_oracles")
        if not isinstance(saved_rows, list) or not isinstance(saved_oracles, dict):
            raise ValueError("saved run rows or oracles are invalid")
        for row in saved_rows:
            if not isinstance(row, dict):
                raise ValueError("invalid saved search row")
            row["method"] = IFBranchMethod(row["method"])
            row["verdict"] = LIFVerdict(row["verdict"])
            row["historical_oracle"] = LIFVerdict(row["historical_oracle"])
            rows.append(row)
        for sample, oracle in saved_oracles.items():
            if not isinstance(sample, str) or not isinstance(oracle, dict):
                raise ValueError("invalid saved oracle row")
            oracle["verdict"] = LIFVerdict(oracle["verdict"])
            oracles[sample] = oracle

    def save_summary() -> None:
        summary = {"config": run_config, "rows": rows, "budget_one_oracles": oracles,
                   "aggregate": aggregate(rows), "expected_searches": len(cases) * len(methods),
                   "completed_searches": len(rows)}
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(summary, indent=2) + "\n")
        temporary.replace(output)

    progress_path = args.output / "search_progress.json"

    def save_progress(payload: dict[str, object]) -> None:
        temporary = progress_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        temporary.replace(progress_path)

    save_summary()
    for case in cases:
        image = images[case.sample]
        baseline = forward(config, weights, image)
        if baseline != case.prediction or int(labels[case.sample]) != case.label:
            raise ValueError(f"historical baseline differs for sample {case.sample}")
        if norm is IFTimeNorm.L1 and case.budget == 1 and str(case.sample) not in oracles:
            print(f"oracle d1 sample {case.sample}: exhaustive canonical forward", flush=True)
            oracle = budget_one_oracle(config, weights, image, baseline)
            assert oracle["verdict"] == case.oracle, (case.sample, oracle["verdict"], case.oracle)
            oracles[str(case.sample)] = oracle
        center = tuple(int(value) for value in image.ravel())
        domain = IFTimeDomain(center, case.budget, 4, norm=norm)
        for method in methods:
            if any(row["sample"] == case.sample and row["budget"] == case.budget and row["method"] == method for row in rows):
                continue
            timeout = None if args.no_timeout else args.timeout if args.timeout is not None else case.timeout
            limit_label = "unlimited" if timeout is None else f"{timeout}s"
            print(f"start d{case.budget} sample {case.sample} {method.value}, limit={limit_label}", flush=True)

            def report_progress(progress: IFBranchProgress) -> None:
                payload = {"sample": case.sample, "budget": case.budget, "norm": norm, "relaxation": relaxation,
                           "updated_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
                           "verdict": None, **asdict(progress)}
                save_progress(payload)

            def report_lp_failure(failure: IFLPFailure) -> None:
                directory = args.output / "lp_failures"
                directory.mkdir(exist_ok=True)
                stem = directory / f"s{case.sample}_{method.value}"
                np.savez_compressed(stem.with_suffix(".npz"), objective=failure.objective,
                                    rows=failure.constraint_matrix, targets=failure.constraint_values)
                stem.with_suffix(".json").write_text(json.dumps({
                    "sample": case.sample, "budget": case.budget, "norm": norm, "method": method,
                    "layer": failure.layer, "neuron": failure.neuron, "side": failure.side,
                    "iteration": failure.iteration, "status": failure.status, "message": failure.message,
                    "lp_solver": run_config["lp_solver"], "source_sha256": run_config["source_sha256"],
                }, indent=2) + "\n")

            result = verify_if_branch_and_bound(config, weights, domain,
                                                method=method, timeout=timeout,
                                                relaxation=relaxation, guard_roundoff=True,
                                                on_progress=report_progress, on_lp_failure=report_lp_failure)
            save_progress({"sample": case.sample, "budget": case.budget, "norm": norm,
                           "relaxation": relaxation, **result_payload(result)})
            if result.witness is not None:
                replay = np.asarray(result.witness).reshape(28, 28)
                assert domain.contains(tuple(int(value) for value in replay.ravel()))
                assert forward(config, weights, replay) == result.witness_prediction != baseline
            if case.oracle in (LIFVerdict.ROBUST, LIFVerdict.NOT_ROBUST) and result.verdict in (LIFVerdict.ROBUST, LIFVerdict.NOT_ROBUST):
                assert result.verdict is case.oracle, (case, result.verdict)
            row = {"sample": case.sample, "budget": case.budget, "label": case.label,
                   "reference_budget": case.reference_budget,
                   "historical_oracle": case.oracle, "timeout": timeout, **result_payload(result)}
            rows.append(row)
            save_summary()
            print(f"done {result.verdict.value}: {result.seconds:.3f}s, nodes={result.nodes}, "
                  f"CROWN={result.crown_calls}/{result.crown_prunes}", flush=True)
    print(json.dumps(aggregate(rows), indent=2))


if __name__ == "__main__":
    main()
