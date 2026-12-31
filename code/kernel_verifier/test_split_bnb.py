#!/usr/bin/env python3
"""Run the BnB verifier on held-out MNIST test samples.

Samples: the first N correctly classified test inputs with a unique earliest
output spike in a seeded permutation of the test set (same rule as
reviewer_incidence_benchmark.py).  Each (sample, Delta, method) is one
subprocess call of batch_test.py with one CPU thread.

Methods
  bcibp   : BnB + budget-coupled IBP (kappa = 100)
  nobound : BnB without a bound
Both use the temporal cutoff, which is certified at Delta = 1 and keeps every
pixel at Delta >= 2 for T = 5.

Requires a code directory whose adv_rob_mnist_module.py honours the
SNN_DATA_SPLIT environment variable (origin/sangki_bab or later).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

VERDICT_RE = re.compile(r"^(?:INFO:root:)?(Not robust|Robust) for sample .* delta=(\d+)", re.MULTILINE)
TIME_RE = re.compile(r"Checking done in time (\d+\.?\d*)")
FILTER_RE = re.compile(r"Filtered pixels:\s*(\d+)\s*->\s*(\d+)")
IBP_RE = re.compile(r"IBP:\s*(\d+) calls,\s*(\d+) prunes")


def select_examples(code_dir: Path, n_samples: int, n_hidden: int, seed: int):
    sys.path.insert(0, str(code_dir))
    cwd = os.getcwd(); os.chdir(code_dir)
    try:
        from utils.config import CFG
        from utils.load import load_mnist
        from utils.mnist_net import forward, prepare_weights
        cfg = CFG(log_name="test_split_select", subtype="mnist", load_data_func=load_mnist, seed=seed,
                  num_samples=n_samples, deltas=(1,), n_layer_neurons=(784, n_hidden, 10),
                  layer_shapes=((28, 28), (n_hidden, 1), (10, 1)), num_steps=5)
        weights = prepare_weights(cfg=cfg, subtype="mnist", load_data_func=load_mnist)
        _, _, images, labels = load_mnist(cfg)
        rng = np.random.default_rng(seed)
        selected = []
        for idx in rng.permutation(len(images)):
            ft: list = []
            pred = int(forward(cfg, weights, images[int(idx)], ft))
            if int((ft[-1] == np.min(ft[-1])).sum()) != 1 or pred != int(labels[int(idx)]):
                continue
            selected.append({"index": int(idx), "label": int(labels[int(idx)])})
            if len(selected) == n_samples:
                break
    finally:
        os.chdir(cwd)
    return selected


def run_one(code_dir: Path, idx: int, n_hidden: int, delta: int, method: str, timeout: float, tag: str,
            cutoff: bool = True):
    env = os.environ.copy()
    env.update({
        "SNN_BNB_LEGACY_ACTIVE_SET": "1" if cutoff else "0", "SNN_BNB_EFFICIENT": "0", "SNN_BNB_PSM": "0",
        "SNN_BNB_IBP": "1" if method == "bcibp" else "0", "SNN_BNB_IBP_COUPLED": "1",
        "SNN_BNB_IBP_EVERY": "100", "SNN_DATA_SPLIT": "test",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "PYTHONWARNINGS": "ignore",
    })
    cmd = [sys.executable, "batch_test.py", "-p", f"{tag}_{method}_idx{idx}_d{delta}", "--test-type", "mnist",
           "--np", "--n-hidden-neurons", str(n_hidden), "--num-steps", "5", "--delta-max", str(delta),
           "--manual-indices", str(idx), "--seed", "42"]
    tic = time.time()
    try:
        proc = subprocess.run(cmd, cwd=code_dir, env=env, capture_output=True, text=True, timeout=timeout)
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        m = VERDICT_RE.search(text)
        verdict = "not_robust" if m and m.group(1) == "Not robust" else "robust" if m else "error"
    except subprocess.TimeoutExpired as exc:
        text = "".join(x if isinstance(x, str) else (x.decode(errors="ignore") if x else "")
                       for x in (exc.stdout, exc.stderr))
        verdict = "timeout"
    t, f, i = TIME_RE.search(text), FILTER_RE.search(text), IBP_RE.search(text)
    return {"index": idx, "n_hidden": n_hidden, "delta": delta, "method": method, "verdict": verdict,
            "wall_time_s": time.time() - tic, "solver_time_s": float(t.group(1)) if t else None,
            "pixels_before": int(f.group(1)) if f else None, "pixels_after": int(f.group(2)) if f else None,
            "ibp_calls": int(i.group(1)) if i else None, "ibp_prunes": int(i.group(2)) if i else None,
            "output_tail": text[-800:] if verdict == "error" else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", type=Path, required=True)
    ap.add_argument("--n-hidden", type=int, default=200)
    ap.add_argument("--n-samples", type=int, default=50)
    ap.add_argument("--deltas", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--nobound-samples", type=int, default=10,
                    help="number of leading samples on which the unbounded BnB is also run")
    ap.add_argument("--nobound-deltas", type=int, nargs="*", default=[2])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=320.0, help="wall-clock limit per run (includes ~7 s loading)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-cutoff", action="store_true",
                    help="branch over all input pixels (no temporal cutoff); identical to the default at Delta >= 2, T = 5")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    code_dir = args.code_dir.resolve()
    selected = select_examples(code_dir, args.n_samples, args.n_hidden, args.seed)
    jobs = [(ex["index"], d, "bcibp") for d in args.deltas for ex in selected]
    jobs += [(ex["index"], d, "nobound") for d in args.nobound_deltas for ex in selected[:args.nobound_samples]]
    tag = time.strftime("%m%d%H%M%S")
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, code_dir, idx, args.n_hidden, d, m, args.timeout, tag, not args.no_cutoff): (idx, d, m)
                for idx, d, m in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            row = fut.result(); rows.append(row)
            print(f"[{k}/{len(jobs)}] h={args.n_hidden} idx={row['index']} d={row['delta']} {row['method']:>7} "
                  f"{row['verdict']:>10} solver={row['solver_time_s']} ibp={row['ibp_prunes']}/{row['ibp_calls']} "
                  f"px={row['pixels_after']}/{row['pixels_before']}", flush=True)
            args.output.write_text(json.dumps({"config": {k2: str(v) for k2, v in vars(args).items()},
                                               "selected": selected, "results": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
