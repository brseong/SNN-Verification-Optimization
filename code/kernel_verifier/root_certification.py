#!/usr/bin/env python3
"""Root-level certification rate of KIB as a function of the budget.

For held-out MNIST test samples (same selection rule as test_split_bnb.py) and
each budget Delta, a sample counts as certified if the bound proves robustness
at the BnB root for every budget split (rem_neg, rem_pos) with
rem_neg + rem_pos = Delta.  This is a sound but incomplete certificate; no
search is performed.  Coupled = budget-coupled knapsack (KIB); uncoupled =
per-pixel interval bound.

Run from a directory containing data/mnist/MNIST/raw and models/.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from utils.config import CFG
from utils.load import load_mnist
from utils.mnist_net import forward, prepare_weights
from utils.dictionary_mnist import threshold
from bnb_ibp import ibp_prove_robust, ibp_prove_robust_budgeted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--n-samples", type=int, default=50)
    ap.add_argument("--max-delta", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=str, required=True)
    args = ap.parse_args()

    T = 5
    cfg = CFG(log_name="root_cert", subtype="mnist", load_data_func=load_mnist, seed=args.seed,
              num_samples=args.n_samples, deltas=(1,), n_layer_neurons=(784, args.hidden, 10),
              layer_shapes=((28, 28), (args.hidden, 1), (10, 1)), num_steps=T)
    weights = prepare_weights(cfg=cfg, subtype="mnist", load_data_func=load_mnist)
    w1, w2_flat = weights[0], weights[1][:, :, 0]
    _, _, images, labels = load_mnist(cfg)
    rng = np.random.default_rng(args.seed)
    indices = []
    for i in rng.permutation(len(images)):
        ft: list = []
        pred = int(forward(cfg, weights, images[int(i)], ft))
        if int((ft[-1] == np.min(ft[-1])).sum()) == 1 and pred == int(labels[int(i)]):
            indices.append(int(i))
        if len(indices) == args.n_samples:
            break

    all_pixels = np.array([(x, y) for x in range(28) for y in range(28)], dtype=int)
    rows = []
    for idx in indices:
        img = images[idx].astype(int)
        y_hat = int(forward(cfg, weights, img))
        row = {"idx": idx, "pred": y_hat}
        for name, fn in (("coupled", ibp_prove_robust_budgeted), ("uncoupled", ibp_prove_robust)):
            alive = True
            for delta in range(1, args.max_delta + 1):
                tic = time.time()
                ok = alive and all(
                    fn(pixel_img=img.copy(), remaining_pixels=all_pixels, rem_neg=rn, rem_pos=delta - rn,
                       w1=w1, w2_flat=w2_flat, num_steps=T, threshold=threshold,
                       orig_pred=y_hat, num_classes=10)
                    for rn in range(delta + 1))
                row[f"{name}_d{delta}"] = {"certified": bool(ok), "time_s": time.time() - tic}
                alive = ok                    # robustness at Delta implies robustness at Delta - 1
        rows.append(row)
        print(idx, y_hat, "coupled:", "".join("Y" if row[f"coupled_d{d}"]["certified"] else "." for d in range(1, args.max_delta + 1)),
              "uncoupled:", "".join("Y" if row[f"uncoupled_d{d}"]["certified"] else "." for d in range(1, args.max_delta + 1)), flush=True)
    json.dump({"config": vars(args), "rows": rows}, open(args.output, "w"), indent=1)
    for name in ("coupled", "uncoupled"):
        print(name, [sum(r[f"{name}_d{d}"]["certified"] for r in rows) for d in range(1, args.max_delta + 1)])


if __name__ == "__main__":
    main()
