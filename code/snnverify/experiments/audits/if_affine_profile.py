"""Profile the exact CROWN calls of an oracle-checked cumulative-IF search.

First run audits.if_affine with --suite deep --branch-and-bound. This audit
replays its CROWN node domains through the existing verifier. No verifier
function is replaced. Unprofiled cold/warm cache timings are kept separate
from cProfile timings, whose instrumentation changes execution cost.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import cProfile
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
from types import CodeType

from snnverify.experiments.audits.if_affine import Fixture, deep_fixtures
from snnverify.paths import PROJECT_ROOT
from snnverify.verification.if_affine import IFTimeDomain, _fit_neuron, verify_if_affine
from snnverify.verification.if_bnb import IFBranchMethod


@dataclass(frozen=True)
class FunctionTiming:
    filename: str
    line: int
    function: str
    calls: int
    self_seconds: float
    cumulative_seconds: float


@dataclass(frozen=True)
class ReplayNode:
    domain: IFTimeDomain
    proved: bool


def read_reference(path: Path) -> dict[str, dict[str, object]]:
    payload: object = json.loads(path.read_bytes())
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        raise ValueError("reference must contain an audit rows list")
    rows: dict[str, dict[str, object]] = {}
    for row in payload["rows"]:
        if not isinstance(row, dict) or not all(isinstance(key, str) for key in row):
            raise ValueError("invalid reference row")
        name = row.get("name")
        if not isinstance(name, str) or name in rows:
            raise ValueError("reference names must be unique strings")
        rows[name] = dict(row)
    return rows


def replay_nodes(fixture: Fixture, reference: dict[str, object]) -> tuple[int, list[ReplayNode]]:
    for key, actual in (
        ("weights", [matrix.tolist() for matrix in fixture.weights]), ("center", list(fixture.center)),
        ("steps", fixture.steps), ("budget", fixture.budget),
    ):
        if reference[key] != actual:
            raise ValueError(f"reference fixture differs: {fixture.name}, {key}")
    prediction = reference["prediction"]
    if not isinstance(prediction, int):
        raise ValueError("reference prediction must be an integer")
    methods = reference["branch_and_bound"]
    if not isinstance(methods, list):
        raise ValueError("reference needs branch-and-bound results")
    nodes = []
    expected_calls: int | None = None
    for result in methods:
        if not isinstance(result, dict):
            raise ValueError("invalid branch result")
        method = IFBranchMethod(result["method"])
        if method is not IFBranchMethod.BC_IBP_CROWN:
            continue
        expected_calls = result["crown_calls"]
        for node in result["node_checks"]:
            if node["bc_ibp_proved"]:
                continue
            prefix = node["fixed_prefix"]
            proved = node["crown_proved"]
            if not isinstance(prefix, list) or not all(isinstance(value, int) for value in prefix):
                raise ValueError("invalid fixed prefix")
            if not isinstance(proved, bool):
                raise ValueError("missing CROWN result for a BC-IBP failure")
            domain = IFTimeDomain(fixture.center, fixture.budget, fixture.steps - 1, tuple(prefix))
            if domain.remaining_budget != node["remaining_budget"]:
                raise ValueError("reference node has an incorrect remaining budget")
            nodes.append(ReplayNode(domain, proved))
    if expected_calls is None or expected_calls != len(nodes):
        raise ValueError("reference CROWN call count does not match its node trace")
    return prediction, nodes


def function_timings(profile: cProfile.Profile) -> list[FunctionTiming]:
    timings = []
    for entry in profile.getstats():
        code = entry.code
        if isinstance(code, CodeType):
            filename, line, function = code.co_filename, code.co_firstlineno, code.co_name
        else:
            filename, line, function = "~", 0, str(code)
        timings.append(FunctionTiming(filename, line, function, entry.callcount, entry.inlinetime, entry.totaltime))
    return timings


def cumulative(timings: list[FunctionTiming], name: str, filename: str) -> float:
    return sum(row.cumulative_seconds for row in timings
               if row.function == name and row.filename.endswith(filename))


def call_count(timings: list[FunctionTiming], name: str, filename: str) -> int:
    return sum(row.calls for row in timings if row.function == name and row.filename.endswith(filename))


def profile_fixture(
    fixture: Fixture, reference: dict[str, object], directory: Path, warm_repeats: int,
) -> tuple[dict[str, object], list[dict[str, object]], list[FunctionTiming]]:
    prediction, nodes = replay_nodes(fixture, reference)
    common: dict[str, object] = {"name": fixture.name, "family": fixture.family,
                               "hidden_layers": len(fixture.weights) - 1, "budget": fixture.budget}
    replay_rows: list[dict[str, object]] = []
    _fit_neuron.cache_clear()
    certificates = []
    cold_seconds = 0.0
    for index, node in enumerate(nodes):
        before = _fit_neuron.cache_info()
        started = time.perf_counter()
        certificate = verify_if_affine(fixture.weights, node.domain, prediction)
        elapsed = time.perf_counter() - started
        after = _fit_neuron.cache_info()
        assert certificate.proved == node.proved, (fixture.name, node.domain.fixed_prefix)
        cold_seconds += elapsed
        certificates.append(certificate)
        replay_rows.append({**common, "node": index, "fixed_prefix": list(node.domain.fixed_prefix),
                            "branch_depth": len(node.domain.fixed_prefix),
                            "remaining_budget": node.domain.remaining_budget, "proved": node.proved,
                            "warm_repeat": 0, "seconds": elapsed,
                            "cache_hits": after.hits - before.hits, "cache_misses": after.misses - before.misses})
    cold_cache = _fit_neuron.cache_info()
    warm_totals = []
    for repeat in range(1, warm_repeats + 1):
        warm_seconds = 0.0
        for index, (node, expected) in enumerate(zip(nodes, certificates)):
            before = _fit_neuron.cache_info()
            started = time.perf_counter()
            certificate = verify_if_affine(fixture.weights, node.domain, prediction)
            elapsed = time.perf_counter() - started
            after = _fit_neuron.cache_info()
            assert certificate == expected, "cache replay changed an exact rational certificate"
            assert after.misses == before.misses, "warm replay unexpectedly rebuilt a local bound"
            warm_seconds += elapsed
            replay_rows.append({**common, "node": index, "fixed_prefix": list(node.domain.fixed_prefix),
                                "branch_depth": len(node.domain.fixed_prefix),
                                "remaining_budget": node.domain.remaining_budget, "proved": node.proved,
                                "warm_repeat": repeat, "seconds": elapsed,
                                "cache_hits": after.hits - before.hits, "cache_misses": 0})
        warm_totals.append(warm_seconds)
    _fit_neuron.cache_clear()
    profile = cProfile.Profile()
    for node, expected in zip(nodes, certificates):
        profile.enable()
        actual = verify_if_affine(fixture.weights, node.domain, prediction)
        profile.disable()
        assert actual == expected, "profiling changed an exact rational certificate"
    timings = function_timings(profile) if nodes else []
    if nodes:
        profile.dump_stats(str(directory / "profiles" / f"{fixture.name}.prof"))
    cache = _fit_neuron.cache_info()
    assert (cache.hits, cache.misses) == (cold_cache.hits, cold_cache.misses)
    own = "verification/if_affine.py"
    total = cumulative(timings, "verify_if_affine", own)
    local = cumulative(timings, "fit_if_neuron_affine", own)
    backward = cumulative(timings, "backward_if_affine", own)
    support = cumulative(timings, "maximum", own)
    fractions = sum(row.self_seconds for row in timings if row.filename.endswith("fractions.py"))
    gcd = sum(row.self_seconds for row in timings if "math.gcd" in row.function)
    result = {
        **common, "crown_calls": len(nodes), "cold_seconds": cold_seconds,
        "warm_mean_seconds": sum(warm_totals) / warm_repeats, "warm_repeats_seconds": warm_totals,
        "cache_hits": cache.hits, "cache_misses": cache.misses,
        "profiled_crown_seconds": total, "local_bounds_seconds": local,
        "new_local_bounds_seconds": cumulative(timings, "_fit_neuron", own),
        "lp_seconds": cumulative(timings, "linprog", "_linprog.py"),
        "lp_calls": call_count(timings, "linprog", "_linprog.py"),
        "cell_points_seconds": cumulative(timings, "_cell_points", own),
        "backward_seconds": backward, "backward_calls": call_count(timings, "backward_if_affine", own),
        "support_seconds": support, "other_seconds": total - local - backward - support,
        "fraction_self_seconds": fractions, "gcd_self_seconds": gcd,
    }
    assert call_count(timings, "fit_if_neuron_affine", own) == cache.hits + cache.misses
    assert call_count(timings, "_fit_neuron", own) == cache.misses
    return result, replay_rows, timings


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path,
                        default=PROJECT_ROOT / "results/if_affine_profile_deep_20261127/baseline/summary.json")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/if_affine_profile_deep_20261127")
    parser.add_argument("--hidden-depths", type=int, nargs="+", default=[1, 3, 7, 15])
    parser.add_argument("--models-per-depth", type=int, default=8)
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warm-repeats", type=int, default=2)
    args = parser.parse_args()
    if args.warm_repeats < 1:
        parser.error("warm-repeats must be positive")
    reference = read_reference(args.reference)
    cases = deep_fixtures(tuple(args.hidden_depths), args.models_per_depth, tuple(args.budgets), args.width, args.seed)
    if {fixture.name for fixture in cases} != set(reference):
        raise ValueError("reference and replay fixture sets differ")
    (args.output / "profiles").mkdir(parents=True, exist_ok=True)
    rows = []
    nodes = []
    functions: dict[tuple[str, int, str], list[FunctionTiming]] = defaultdict(list)
    for fixture in cases:
        row, replay, timings = profile_fixture(fixture, reference[fixture.name], args.output, args.warm_repeats)
        rows.append(row)
        nodes.extend(replay)
        for timing in timings:
            functions[timing.filename, timing.line, timing.function].append(timing)
        print(f"{fixture.name}: CROWN={row['crown_calls']} hits={row['cache_hits']} misses={row['cache_misses']} "
              f"cold={row['cold_seconds']:.4f}s warm={row['warm_mean_seconds']:.4f}s", flush=True)
    function_rows: list[dict[str, object]] = [asdict(FunctionTiming(
        filename, line, function, sum(row.calls for row in values),
        sum(row.self_seconds for row in values), sum(row.cumulative_seconds for row in values),
    )) for (filename, line, function), values in functions.items()]
    function_rows.sort(key=lambda row: float(str(row["self_seconds"])), reverse=True)
    totals = {key: sum(float(str(row[key])) for row in rows) for key in rows[0]
              if key not in {"name", "family", "hidden_layers", "budget", "warm_repeats_seconds"}}
    summary = {
        "cases": len(rows), "reference": str(args.reference),
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "protocol": {
            "cases": "identical weights, centers, horizons, budgets and CROWN node domains to the reference",
            "cold": "clear local-bound cache once per search; reuse between nodes exactly as in the search",
            "warm": "replay the same nodes with every local bound cached; no bound is rebuilt",
            "warm_repeats": args.warm_repeats,
            "profile": "separate cProfile replay; its times include instrumentation overhead",
            "validation": "all replays return identical full exact-rational certificates; original node proofs were oracle-checked",
            "time_partition": "local_bounds, backward, support, other are disjoint; LP and cell_points are subsets of local_bounds",
            "fraction_time": "self time of fractions.py and math.gcd; overlaps the stage partition",
        },
        "totals": totals, "rows": rows,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv(args.output / "cases.csv", rows)
    write_csv(args.output / "nodes.csv", nodes)
    write_csv(args.output / "functions.csv", function_rows)
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
