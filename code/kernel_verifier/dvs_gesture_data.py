#!/usr/bin/env python3
"""DVS128 Gesture (IBM, CC BY 4.0) to single-spike TTFS inputs.

    python dvs_gesture_data.py --dir code/data/dvsgesture/DvsGesture --size 32 --T 8 --window-ms 1000
writes  <dir>/../dvsg_ttfs_S32_T8_W1000.npz  with x_train, y_train, x_test, y_test

Each recording (AEDAT 3.1) is cut into gesture segments with its _labels.csv file; the official split
trials_to_train.txt / trials_to_test.txt is used (users 1-23 train, 24-29 test).  For a segment, the events
in the first `window` microseconds are pooled to a size x size grid per polarity (128 / size pixels per cell),
and every cell keeps the time of its first event, quantised to T-1 bins: bin = floor(t * (T-1) / window) in
[0, T-2]; a cell without an event in the window gets T-1 (no spike).  Inputs are flattened as
(polarity, y, x).  All 11 classes are kept (class 11 is "other gestures").
"""
from __future__ import annotations

import argparse
import os
import struct

import numpy as np


def read_aedat31(path):
    """Polarity events of an AEDAT 3.1 file: timestamps (us), x, y, polarity."""
    with open(path, "rb") as f:
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no end of header")
            if line.startswith(b"#!END-HEADER"):
                break
        buf = f.read()
    ts, xs, ys, ps = [], [], [], []
    pos = 0
    while pos + 28 <= len(buf):
        etype, _src, esize, _off, _ovf, _cap, enum, _valid = struct.unpack_from("<HHIIIIII", buf, pos)
        pos += 28
        n = esize * enum
        if etype == 1 and esize == 8:
            ev = np.frombuffer(buf, dtype="<u4", count=2 * enum, offset=pos).reshape(-1, 2)
            data = ev[:, 0]
            xs.append((data >> 17) & 0x1FFF)
            ys.append((data >> 2) & 0x1FFF)
            ps.append((data >> 1) & 0x1)
            ts.append(ev[:, 1])
        pos += n
    cat = lambda a: np.concatenate(a).astype(np.int64) if a else np.zeros(0, dtype=np.int64)
    return cat(ts), cat(xs), cat(ys), cat(ps)


def encode(ts, xs, ys, ps, size, T, window):
    img = np.full((2, size, size), T - 1, dtype=np.int64)
    keep = (ts >= 0) & (ts < window) & (xs < 128) & (ys < 128)
    if not keep.any():
        return img.reshape(-1)
    ts, xs, ys, ps = ts[keep], xs[keep], ys[keep], ps[keep]
    cell = 128 // size
    b = np.minimum((ts * (T - 1)) // window, T - 2)
    idx = ps * size * size + (ys // cell) * size + (xs // cell)
    flat = img.reshape(-1)
    np.minimum.at(flat, idx, b)
    return flat


def encode_multi(ts, xs, ys, ps, size, T, window, sub):
    """sub consecutive windows of length window, one first-event map per window (channels stacked first)."""
    return np.concatenate([encode(ts - k * window, xs, ys, ps, size, T, window) for k in range(sub)])


def build(dirname, trials, size, T, window, sub=1, crops=1):
    """crops > 1: several start offsets per gesture, evenly spaced over the part of the segment that leaves room
    for sub * window (data augmentation for the training split)."""
    X, Y = [], []
    for name in trials:
        path = os.path.join(dirname, name)
        lab = np.loadtxt(path[:-6] + "_labels.csv", skiprows=1, delimiter=",", dtype=np.int64, ndmin=2)
        ts, xs, ys, ps = read_aedat31(path)
        for cls, t0, t1 in lab:
            m = (ts >= t0) & (ts < t1)
            span = max(0, (t1 - t0) - sub * window)
            starts = [0] if crops == 1 else [int(span * i / (crops - 1)) for i in range(crops)]
            for st in starts:
                X.append(encode_multi(ts[m] - t0 - st, xs[m], ys[m], ps[m], size, T, window, sub))
                Y.append(int(cls) - 1)
    return np.stack(X), np.asarray(Y, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder with the .aedat files and trials_to_*.txt")
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--window-ms", type=int, default=1000)
    ap.add_argument("--sub", type=int, default=1, help="number of consecutive windows, one input channel pair each")
    ap.add_argument("--crops", type=int, default=1, help="start offsets per training gesture (augmentation)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    read = lambda f: [l.strip() for l in open(os.path.join(args.dir, f)) if l.strip().endswith(".aedat")]
    w = args.window_ms * 1000
    xtr, ytr = build(args.dir, read("trials_to_train.txt"), args.size, args.T, w, args.sub, args.crops)
    xte, yte = build(args.dir, read("trials_to_test.txt"), args.size, args.T, w, args.sub, 1)
    tag = f"S{args.size}_T{args.T}_W{args.window_ms}" + (f"_K{args.sub}" if args.sub > 1 else "") + \
          (f"_C{args.crops}" if args.crops > 1 else "")
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.dir)), f"dvsg_ttfs_{tag}.npz")
    np.savez_compressed(out, x_train=xtr, y_train=ytr, x_test=xte, y_test=yte)
    act = (xtr < args.T - 1).mean()
    print(f"{out}: train {xtr.shape} test {xte.shape} classes {np.bincount(ytr)} active inputs {act:.3f}")


if __name__ == "__main__":
    main()
