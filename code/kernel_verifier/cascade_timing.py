#!/usr/bin/env python3
"""Does a cascade "KIB, then the CROWN-style bound, then search" make the verifier faster?

For every input decided by the verifier (a result file of kernel_experiment.py)
the cascade costs: the verifier's time if KIB certifies at the root;
otherwise the CROWN-style root bound (crown_kernel.py, heuristic slopes) and,
if that fails too, the verifier's time as measured.  Runs that inherit a
witness from a smaller budget are skipped.

    python cascade_timing.py --net models_kernel/if_T5_h200/net.npz --results results/kernel_if_T5_h200.json \
        --deltas 2 3 4 --output results/cascade_if_T5_h200.json
"""
from __future__ import annotations

import argparse
import json
import time

import ttfs_kernel as tk
from crown_kernel import crown_root_certificate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", type=str, default=None)
    ap.add_argument("--legacy-dir", type=str, default=None)
    ap.add_argument("--legacy-T", type=int, default=5)
    ap.add_argument("--results", type=str, required=True)
    ap.add_argument("--deltas", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--output", type=str, required=True)
    args = ap.parse_args()
    net = tk.load_net(args.net) if args.net else tk.load_legacy(args.legacy_dir, args.legacy_T)
    res = json.load(open(args.results))
    cfg = res["config"]
    x = (tk.load_npz_times(cfg["npz"], cfg.get("split", "test"))[0] if cfg.get("npz")
         else tk.load_times(cfg.get("dataset", "mnist"), cfg.get("split", "test"), net.T)[0])
    out = {}
    for d in args.deltas:
        k = str(d)
        tot_v = tot_c = 0.0
        n, extra = 0, []
        for r in res["rows"]:
            b = r["bnb"][k]
            if b["verdict"] not in ("robust", "not_robust") or b.get("inherited"):
                continue
            n += 1
            tot_v += b["time_s"]
            if r["root_coupled"][k]:
                tot_c += b["time_s"]
                continue
            t0 = time.perf_counter()
            ok, _ = crown_root_certificate(net, x[r["idx"]], r["pred"], d)
            tc = time.perf_counter() - t0
            if ok:
                tot_c += tc
                extra.append({"idx": r["idx"], "verifier_s": b["time_s"], "crown_s": tc})
            else:
                tot_c += tc + b["time_s"]
        out[d] = {"inputs": n, "verifier_total_s": tot_v, "cascade_total_s": tot_c, "extra_root_proofs": extra}
        print(f"Delta={d}: inputs {n}, verifier {tot_v:.1f}s, cascade {tot_c:.1f}s, extra root proofs {len(extra)}",
              flush=True)
    json.dump({"config": vars(args), "by_delta": out}, open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()
