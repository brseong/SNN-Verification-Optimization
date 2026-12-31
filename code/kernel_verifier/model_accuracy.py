#!/usr/bin/env python3
"""Held-out test accuracy of the verified TTFS networks and a rounding-error
bound for their potentials.

Accuracy uses the reference simulator (utils/mnist_net.py::forward) on the
official test split.  The rounding bound is the standard a-priori bound for
floating-point summation in any order, gamma_n * sum|w| with
gamma_n = n*u/(1-n*u), u = 2**-53, taken over all neurons of a layer; a
threshold comparison whose margin exceeds it has the same outcome in exact
arithmetic.

Run from a directory containing data/ and models/.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from utils.config import CFG
from utils.load import load_mnist, load_cifar
from utils.mnist_net import forward, prepare_weights


def load_fmnist_test(cfg):
    from torchvision.datasets import FashionMNIST
    d = FashionMNIST("./data/", train=False, download=True)
    imgs = d.data.numpy().astype(int)
    enc = np.floor((255 - imgs) * (cfg.num_steps - 1) / 255).astype(int)
    return enc, d.targets.numpy()


def gamma(n):
    u = 2.0 ** -53
    return n * u / (1 - n * u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--fmnist-limit", type=int, default=1000)
    args = ap.parse_args()
    jobs = [
        ("mnist", 5, (784, 100, 10), None), ("mnist", 5, (784, 200, 10), None),
        ("mnist", 5, (784, 300, 10), None), ("mnist", 5, (784, 500, 10), None),
        ("mnist", 5, (784, 100, 100, 10), None), ("mnist", 5, (784, 200, 200, 10), None),
        ("cifar", 5, (3072, 512, 10), None),
        ("fmnist", 256, (784, 512, 10), args.fmnist_limit), ("fmnist", 256, (784, 1024, 10), args.fmnist_limit),
    ]
    shapes = {"mnist": (28, 28), "fmnist": (28, 28), "cifar": (96, 32)}
    cache, out = {}, []
    for subtype, T, layers, limit in jobs:
        cfg = CFG(log_name="acc", subtype=subtype, load_data_func=load_mnist, n_layer_neurons=layers,
                  layer_shapes=(shapes[subtype], *[(h, 1) for h in layers[1:]]), num_steps=T)
        try:
            weights = prepare_weights(cfg=cfg, subtype=subtype, load_data_func=None)
            key = (subtype, T)
            if key not in cache:
                if subtype == "mnist":
                    cache[key] = load_mnist(cfg)[2:]
                elif subtype == "cifar":
                    cache[key] = load_cifar(cfg)[2:]
                else:
                    cache[key] = load_fmnist_test(cfg)
            X, y = cache[key]
            n = len(X) if limit is None else min(limit, len(X))
            correct = sum(int(forward(cfg, weights, X[i].astype(int))) == int(y[i]) for i in range(n))
            bounds = []
            for w in weights:
                w2 = np.abs(np.asarray(w, dtype=np.float64)).reshape(w.shape[0], -1)
                bounds.append(float(gamma(w2.shape[1] + 4) * w2.sum(axis=1).max()))
            row = {"dataset": subtype, "T": T, "layers": layers, "n_test": n, "accuracy": correct / n,
                   "rounding_bound_per_layer": bounds}
        except Exception as exc:                                   # missing data or weights
            row = {"dataset": subtype, "T": T, "layers": layers, "error": repr(exc)[:200]}
        out.append(row); print(row, flush=True)
    json.dump(out, open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()
