#!/usr/bin/env python3
"""Vectorised exhaustive enumeration of the clipped L1 ball for Delta <= 2.

For every admissible perturbation of the input spike times the network is
simulated exactly (same semantics as utils/mnist_net.py::forward) and the
predicted class is compared with the baseline prediction.  The result is an
exact verdict (robust / not_robust) plus a replayed witness when not robust.

This is (a) the honest non-bounding baseline for small budgets and (b) the
ground truth for the multi-hidden experiments, where the per-neuron max/min
envelope ("CLEB") computed from the same enumeration can be inconclusive.

Run from a directory that contains  data/mnist/MNIST/raw  and  models/ :
    OMP_NUM_THREADS=1 python exact_enumeration.py --hidden 200 --deltas 1 2 \
        --indices 41905 7296 1639 48598 18024 16049 14628 9144 48265 6717
    OMP_NUM_THREADS=1 python exact_enumeration.py --hidden 100 100 --deltas 1 2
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


def spike_times(V, T):
    """V: (B, n, T+1) cumulative potentials.  s = first crossing + 1, clamp T-1."""
    Vc = V.copy()
    Vc[:, :, T] = threshold + 1.0                      # sentinel: never-crossing -> T-1
    return np.clip(np.argmax(Vc > threshold, axis=2) + 1, 0, T - 1)


def run_batch(V_h1, mats, T, t_grid):
    """Forward a batch of first-hidden potentials through the remaining layers.
    Returns (predicted class (B,), min |V - theta| over all used potentials)."""
    margin = np.abs(V_h1[:, :, :T - 1] - threshold).min()
    V = V_h1
    for W in mats:                                    # W: (n_out, n_in)
        s = spike_times(V, T)                         # (B, n_in)
        fm = (s[:, :, None] <= t_grid[None, None, :]).astype(np.float64)
        V = np.matmul(W[None, :, :], fm)              # (B, n_out, T+1)
        margin = min(margin, np.abs(V[:, :, :T - 1] - threshold).min())
    s_out = spike_times(V, T)
    return np.argmin(s_out, axis=1), float(margin), V  # argmin: lowest index on ties


def enumerate_exact(img, weights, T, delta, y_hat, chunk=4096, envelope=None):
    """Exact verdict by enumeration.  If `envelope` is a dict and the input is
    robust, it receives the per-budget-split extrema of the output potentials
    (the CLEB envelope): envelope["V_max"], envelope["V_min"] with shape
    (delta + 1, n_out, T + 1), split k meaning (rem_neg, rem_pos) = (k, delta - k)."""
    assert delta in (1, 2)
    w1 = weights[0].astype(np.float64)                 # (n_h1, 28, 28)
    mats = [np.asarray(w, dtype=np.float64).reshape(w.shape[0], w.shape[1]) for w in weights[1:]]
    t_grid = np.arange(T + 1)
    fire = (img[:, :, None] <= t_grid[None, None, :]).astype(np.float64)
    V_base = np.einsum("hxy,xyt->ht", w1, fire)        # (n_h1, T+1)

    opt_pix, opt_off, opt_dV = [], [], []
    for x in range(img.shape[0]):
        for y in range(img.shape[1]):
            sp = int(img[x, y])
            for d in range(-delta, delta + 1):
                ns = sp + d
                if d == 0 or ns < 0 or ns > T - 1:
                    continue
                ind = (ns <= t_grid).astype(np.float64) - (sp <= t_grid).astype(np.float64)
                opt_pix.append(x * img.shape[1] + y); opt_off.append(d)
                opt_dV.append(np.outer(w1[:, x, y], ind))
    opt_pix = np.array(opt_pix); opt_off = np.array(opt_off); opt_dV = np.stack(opt_dV)

    n_cand, min_margin = 1, np.inf
    witness = None
    opt_cn = np.maximum(-opt_off, 0); opt_cp = np.maximum(opt_off, 0)   # negative / positive shift cost
    _, _, V_out_base = run_batch(V_base[None], mats, T, t_grid)
    env_max = np.repeat(V_out_base, delta + 1, axis=0)                  # (delta+1, n_out, T+1)
    env_min = env_max.copy()

    def scan(V_h1, describe, cn, cp):
        nonlocal n_cand, min_margin, witness
        pred, m, V_out = run_batch(V_h1, mats, T, t_grid)
        n_cand += len(pred); min_margin = min(min_margin, m)
        bad = np.nonzero(pred != y_hat)[0]
        if len(bad) and witness is None:
            witness = describe(int(bad[0]))
        if envelope is not None:
            for k in range(delta + 1):                                  # split (rem_neg, rem_pos) = (k, delta-k)
                mask = (cn <= k) & (cp <= delta - k)
                if mask.any():
                    env_max[k] = np.maximum(env_max[k], V_out[mask].max(axis=0))
                    env_min[k] = np.minimum(env_min[k], V_out[mask].min(axis=0))

    # single-pixel shifts with |offset| <= delta
    for s in range(0, len(opt_pix), chunk):
        e = min(s + chunk, len(opt_pix))
        scan(V_base[None] + opt_dV[s:e],
             lambda k, s=s: [(int(opt_pix[s + k]), int(opt_off[s + k]))],
             opt_cn[s:e], opt_cp[s:e])
        if witness is not None:
            return "not_robust", n_cand, min_margin, witness
    # pairs of distinct pixels, each shifted by one step (delta = 2 only)
    if delta == 2:
        unit = np.nonzero(np.abs(opt_off) == 1)[0]
        iu, ju = np.triu_indices(len(unit), k=1)
        keep = opt_pix[unit[iu]] != opt_pix[unit[ju]]
        iu, ju = unit[iu[keep]], unit[ju[keep]]
        for s in range(0, len(iu), chunk):
            e = min(s + chunk, len(iu))
            a, b = iu[s:e], ju[s:e]
            scan(V_base[None] + opt_dV[a] + opt_dV[b],
                 lambda k, a=a, b=b: [(int(opt_pix[a[k]]), int(opt_off[a[k]])),
                                      (int(opt_pix[b[k]]), int(opt_off[b[k]]))],
                 opt_cn[a] + opt_cn[b], opt_cp[a] + opt_cp[b])
            if witness is not None:
                return "not_robust", n_cand, min_margin, witness
    if envelope is not None:
        envelope["V_max"], envelope["V_min"] = env_max, env_min
    return "robust", n_cand, min_margin, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, nargs="+", required=True)
    ap.add_argument("--tmax", type=int, default=4)
    ap.add_argument("--deltas", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--n-samples", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--indices", type=int, nargs="*", default=None,
                    help="explicit training-set indices (default: seeded permutation as in cleb_benchmark.py)")
    ap.add_argument("--test-select", type=int, default=0,
                    help="use the held-out test split and take the first N correctly classified inputs "
                         "with a unique earliest output spike in a seeded permutation "
                         "(same rule as test_split_bnb.py)")
    ap.add_argument("--output", type=str, required=True)
    args = ap.parse_args()

    T = args.tmax + 1
    n_layer = tuple([784] + list(args.hidden) + [10])
    cfg = CFG(log_name="exact_enum", subtype="mnist", load_data_func=load_mnist, seed=args.seed,
              num_samples=args.n_samples, deltas=tuple(args.deltas), n_layer_neurons=n_layer,
              layer_shapes=((28, 28), *[(h, 1) for h in args.hidden], (10, 1)), num_steps=T)
    weights = prepare_weights(cfg=cfg, subtype="mnist", load_data_func=load_mnist)
    images, labels, images_test, labels_test = load_mnist(cfg)   # default: training split, as in the paper runs
    if args.test_select:
        images, labels = images_test, labels_test
        rng = np.random.default_rng(args.seed)
        indices = []
        for i in rng.permutation(len(images)):
            ft: list = []
            pred = int(forward(cfg, weights, images[int(i)], ft))
            if int((ft[-1] == np.min(ft[-1])).sum()) == 1 and pred == int(labels[int(i)]):
                indices.append(int(i))
            if len(indices) == args.test_select:
                break
    elif args.indices:
        indices = args.indices
    else:
        np.random.seed(args.seed)
        indices = [int(i) for i in np.random.permutation(len(images))[:args.n_samples]]

    rows = []
    for idx in indices:
        img = images[idx].astype(int)
        y_hat = int(forward(cfg, weights, img)); true = int(labels[idx])
        row = {"idx": idx, "pred": y_hat, "true": true, "forward_correct": y_hat == true}
        if y_hat == true:
            for delta in args.deltas:
                tic = time.time()
                verdict, n_cand, margin, wit = enumerate_exact(img, weights, T, delta, y_hat)
                dt = time.time() - tic
                replay = None
                if wit is not None:                     # replay the witness in the reference simulator
                    adv = img.copy(); cost = 0
                    for pix, off in wit:
                        adv[pix // 28, pix % 28] += off; cost += abs(off)
                    replay = int(forward(cfg, weights, adv))
                    assert replay != y_hat and cost <= delta and adv.min() >= 0 and adv.max() <= T - 1
                row[f"d{delta}"] = {"verdict": verdict, "candidates": n_cand, "time_s": dt,
                                    "min_margin": margin, "witness": wit, "replay_pred": replay}
                print(f"idx={idx:>5} pred={y_hat} delta={delta} {verdict:>10} cand={n_cand:>8} "
                      f"t={dt:7.2f}s margin={margin:.3e} witness={wit} replay={replay}", flush=True)
        else:
            print(f"idx={idx:>5} pred={y_hat} true={true} misclassified, skipped", flush=True)
        rows.append(row)
    json.dump({"config": vars(args), "rows": rows}, open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()
