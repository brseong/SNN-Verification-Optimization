#!/usr/bin/env python3
"""Two-hidden TTFS networks on held-out MNIST test samples.

For the first N correctly classified test inputs with a unique earliest output
spike (seeded permutation) and Delta in {1, 2}:
  exact    : verdict by vectorised exhaustive enumeration (ground truth)
  bcibp    : KIB at the first layer + interval propagation, at the BnB root,
             for every budget split (sound, incomplete)
  cleb     : CLEB envelope from the enumeration, at the BnB root, for every
             budget split (sound, incomplete)

Run from a directory containing data/mnist/MNIST/raw and models/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exact_enumeration import enumerate_exact                      # noqa: E402

from utils.config import CFG                                        # noqa: E402
from utils.load import load_mnist                                   # noqa: E402
from utils.mnist_net import forward, prepare_weights                # noqa: E402
from utils.dictionary_mnist import threshold                        # noqa: E402
from bnb_ibp import ibp_prove_robust_multilayer, _spike_bounds_from_voltage   # noqa: E402
from bnb_ibp_pair import ibp_prove_robust_multilayer_exact_vec, _output_robust_check   # noqa: E402


def root_proof(fn, weights, img, y_hat, delta, T):
    pixels = np.array([(i, j) for i in range(28) for j in range(28)], dtype=int)
    tic = time.time()
    ok = all(fn(pixel_img=img.copy(), remaining_pixels=pixels, rem_neg=rn, rem_pos=delta - rn,
                weights_list=list(weights), num_steps=T, threshold=threshold,
                orig_pred=y_hat, num_classes=10) for rn in range(delta + 1))
    return bool(ok), time.time() - tic


def cleb_from_envelope(env, y_hat, delta, T):
    """CLEB root verdict: every budget split must pass the interval check on
    its exact output-potential envelope (same check as the reference CLEB)."""
    for k in range(delta + 1):
        s_min, s_max = _spike_bounds_from_voltage(env["V_max"][k], env["V_min"][k], threshold, T, min_time=3)
        if not _output_robust_check(s_min, s_max, y_hat, 10):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, nargs=2, required=True)
    ap.add_argument("--train-indices", type=int, nargs="*", default=None,
                    help="validation mode: use these training-split indices instead of the test selection")
    ap.add_argument("--check-reference", type=int, default=3,
                    help="number of leading samples on which the envelope verdict is cross-checked "
                         "against the reference CPU CLEB implementation")
    ap.add_argument("--n-samples", type=int, default=50)
    ap.add_argument("--deltas", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=str, required=True)
    args = ap.parse_args()

    T = 5
    layers = (784, *args.hidden, 10)
    cfg = CFG(log_name="mh_test", subtype="mnist", load_data_func=load_mnist, seed=args.seed,
              num_samples=args.n_samples, deltas=tuple(args.deltas), n_layer_neurons=layers,
              layer_shapes=((28, 28), *[(h, 1) for h in args.hidden], (10, 1)), num_steps=T)
    weights = prepare_weights(cfg=cfg, subtype="mnist", load_data_func=load_mnist)
    tr_x, tr_y, images, labels = load_mnist(cfg)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(images))
    if args.train_indices:
        images, labels, order = tr_x, tr_y, args.train_indices
    rows = []
    for i in order:
        img = images[int(i)].astype(int)
        ft: list = []
        y_hat = int(forward(cfg, weights, img, ft))
        if y_hat != int(labels[int(i)]) or (not args.train_indices and int((ft[-1] == np.min(ft[-1])).sum()) != 1):
            continue
        row = {"idx": int(i), "pred": y_hat}
        for delta in args.deltas:
            tic = time.time()
            env: dict = {}
            verdict, n_cand, margin, wit = enumerate_exact(img, weights, T, delta, y_hat, envelope=env)
            t_exact = time.time() - tic
            bc, t_bc = root_proof(ibp_prove_robust_multilayer, weights, img, y_hat, delta, T)
            # CLEB envelope verdict; on a non-robust input it is inconclusive by soundness
            cl, t_cl = (cleb_from_envelope(env, y_hat, delta, T), 0.0) if verdict == "robust" else (False, 0.0)
            if len(rows) < args.check_reference:
                ref, t_cl = root_proof(ibp_prove_robust_multilayer_exact_vec, weights, img, y_hat, delta, T)
                assert ref == cl, ("envelope verdict differs from reference CLEB", int(i), delta, ref, cl)
            assert not (bc and verdict != "robust") and not (cl and verdict != "robust"), "unsound root proof"
            row[f"d{delta}"] = {"exact": verdict, "candidates": n_cand, "min_margin": margin, "witness": wit,
                                "t_exact": t_exact, "bcibp_root": bc, "t_bcibp": t_bc, "cleb_root": cl, "t_cleb": t_cl}
            print(f"idx={int(i):>5} d={delta} exact={verdict:>10} ({t_exact:6.2f}s) bcibp_root={bc!s:>5} ({t_bc:5.2f}s) "
                  f"cleb_root={cl!s:>5} ({t_cl:6.2f}s)", flush=True)
        rows.append(row)
        json.dump({"config": vars(args), "rows": rows}, open(args.output, "w"), indent=1)
        if len(rows) == args.n_samples:
            break
    for delta in args.deltas:
        k = f"d{delta}"
        R = [r for r in rows if r[k]["exact"] == "robust"]
        print(f"Delta={delta}: R/NR = {len(R)}/{len(rows) - len(R)}; KIB+interval root proofs {sum(r[k]['bcibp_root'] for r in R)}/{len(R)}; "
              f"CLEB root proofs {sum(r[k]['cleb_root'] for r in R)}/{len(R)}")


if __name__ == "__main__":
    main()
