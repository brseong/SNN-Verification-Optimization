"""Branch-and-bound pruning statistics from ETTFS verification results.

Reads one or more ``results.jsonl`` files written by ``snnverify.experiments.ettfs``
and writes a per-case CSV plus a per-(model, mode, delta) JSON aggregate.
Depth is the number of committed time moves at a node; budget is the
remaining L1 budget covered by the bound. Rows written before detailed
statistics existed only carry totals (bound_calls, prunes, exact_forwards).

Usage: python -m snnverify.experiments.ettfs_pruning_stats RESULTS.jsonl... --out PREFIX
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
import csv
import json
from pathlib import Path

CASE_FIELDS = ("model", "mode", "delta", "sample_id", "verdict", "seconds", "bound_seconds", "nodes", "leaves",
               "max_depth", "bound_calls", "prunes", "prune_rate", "root_certified", "exact_forwards",
               "prunes_by_depth", "bound_calls_by_depth", "prunes_by_budget", "bound_calls_by_budget")


def load_rows(paths: Sequence[Path]) -> list[dict[str, object]]:
    """Latest row per (checkpoint, mode, sample, delta, method); later files win."""
    latest: dict[tuple[object, ...], dict[str, object]] = {}
    for path in paths:
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                latest[(row["checkpoint_sha256"], row["mode"], row["sample_id"], row["delta"], row["method"])] = row
    return list(latest.values())


def case(row: dict[str, object]) -> dict[str, object]:
    result = row["result"]
    assert isinstance(result, dict)
    calls = int(result.get("bound_calls", 0))
    prunes = int(result.get("prunes", 0))
    return {
        "model": Path(str(row["checkpoint"])).parent.name, "mode": row["mode"], "delta": row["delta"],
        "sample_id": row["sample_id"], "verdict": result["verdict"], "seconds": round(float(result["seconds"]), 3),
        "bound_seconds": round(float(result.get("bound_seconds", 0.0)), 3), "nodes": result.get("nodes"),
        "leaves": result.get("leaves"), "max_depth": result.get("max_depth"), "bound_calls": calls, "prunes": prunes,
        "prune_rate": round(prunes / calls, 4) if calls else None, "root_certified": result.get("root_certified"),
        "exact_forwards": result.get("exact_forwards", 0),
        **{key: json.dumps(result.get(key), sort_keys=True) if key in result else "" for key in CASE_FIELDS[-4:]},
    }


def aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(Path(str(row["checkpoint"])).parent.name, row["mode"], row["delta"])].append(row)
    output: list[dict[str, object]] = []
    for (model, mode, delta), members in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        totals: Counter[str] = Counter()
        depth_calls: Counter[str] = Counter()
        depth_prunes: Counter[str] = Counter()
        verdicts: Counter[str] = Counter()
        detailed = 0
        for row in members:
            result = row["result"]
            assert isinstance(result, dict)
            verdicts[str(result["verdict"])] += 1
            for key in ("bound_calls", "prunes", "exact_forwards"):
                totals[key] += int(result.get(key, 0))
            if "nodes" in result:
                detailed += 1
                totals["nodes"] += int(result["nodes"])
                totals["root_certified"] += int(bool(result["root_certified"]))
                depth_calls.update({str(k): int(v) for k, v in result["bound_calls_by_depth"].items()})
                depth_prunes.update({str(k): int(v) for k, v in result["prunes_by_depth"].items()})
        output.append({
            "model": model, "mode": mode, "delta": delta, "cases": len(members), "cases_with_detail": detailed,
            "verdicts": dict(verdicts), **dict(totals),
            "prune_rate": round(totals["prunes"] / totals["bound_calls"], 4) if totals["bound_calls"] else None,
            "bound_calls_by_depth": dict(sorted(depth_calls.items(), key=lambda kv: int(kv[0]))),
            "prunes_by_depth": dict(sorted(depth_prunes.items(), key=lambda kv: int(kv[0]))),
            "prune_rate_by_depth": {d: round(depth_prunes[d] / c, 4) for d, c in sorted(depth_calls.items(), key=lambda kv: int(kv[0])) if c},
        })
    return output


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True, help="Output prefix; writes PREFIX_cases.csv and PREFIX.json")
    args = parser.parse_args(argv)
    rows = load_rows(args.results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_name(args.out.name + "_cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, CASE_FIELDS)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (str(r["checkpoint"]), str(r["mode"]), int(r["delta"]), int(r["sample_id"]))):
            writer.writerow(case(row))
    summary = aggregate(rows)
    args.out.with_name(args.out.name + ".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
