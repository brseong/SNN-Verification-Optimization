#!/usr/bin/env python3
"""Bound-only certified accuracy up to Delta = 64 on a whole test split (second scaling study).

Uses certscale_bound.GpuBound / evaluate unchanged (the float64 GPU port of `root_coupled`, potential tie rule);
this file only raises the budget, writes to results/certscale2/ and adds the checks:
  stored_check : verdicts against root_coupled of results/kernel_<name>.json where that file exists
  --numpy-check: verdicts against Net.root_certificate (NumPy reference) on sampled inputs

    python certscale2_bound.py --nets cs2_topk8_nm_if_T8_h200 ... [--dmax 64] [--numpy-check 6]
Writes results/certscale2/bound_<name>.json.
"""
import argparse
import json
import os
import time

import certscale_bound as cb

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "certscale2")
REPORT = [1, 2, 4, 8, 16, 32, 64]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", required=True)
    ap.add_argument("--dmax", type=int, default=64)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--numpy-check", type=int, default=0)
    ap.add_argument("--numpy-deltas", type=int, nargs="*", default=[1, 2, 4, 8, 16])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name in args.nets:
        out = os.path.join(OUT, f"bound_{name}.json")
        if os.path.exists(out) and not args.force:
            continue
        if not os.path.exists(os.path.join(HERE, "models_kernel", name, "net.npz")):
            print(f"{name}: no network, skipped", flush=True)
            continue
        r = cb.evaluate(name, args.dmax, batch=args.batch)
        fail = r["fail"]
        cert = {d: float((fail > d).mean()) for d in range(1, args.dmax + 1)}
        res = {"name": name, "n": r["n"], "clean_acc": r["clean_acc"], "certified_acc": cert,
               "time_s": r["time_s"], "dmax": args.dmax, "tie": "potential",
               "meta": {k: v for k, v in r["meta"].items() if isinstance(v, (int, float, str, list, bool, type(None)))},
               "first_fail": fail.tolist()}
        sc = cb.stored_check(name, r)
        if sc:
            res["stored_check"] = {"compared": sc[0], "mismatch": sc[1]}
        if args.numpy_check:
            tic = time.time()
            n, bad, det = cb.numpy_check(r, args.numpy_check, [d for d in args.numpy_deltas if d <= args.dmax])
            res["numpy_check"] = {"compared": n, "mismatch": bad, "detail": det, "time_s": time.time() - tic}
        json.dump(res, open(out, "w"))
        print(f"{name:34s} n={r['n']} clean {r['clean_acc'] * 100:6.2f} | " + " ".join(f"{cert[d] * 100:5.1f}" for d in REPORT if d <= args.dmax)
              + f" | {r['time_s']:.0f}s stored {sc} numpy {res.get('numpy_check', {}).get('compared')}/{res.get('numpy_check', {}).get('mismatch')}",
              flush=True)


if __name__ == "__main__":
    main()
