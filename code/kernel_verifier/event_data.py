#!/usr/bin/env python3
"""Encode N-MNIST event streams as first-event spike times.

The encoding is the one of the released code (utils/load.py::_events_to_ttfs
with the ATIS reader of snntorch): crop 34x34 to 32x32, two polarity
channels stacked vertically, every (polarity, y, x) input spikes at the time
bucket floor(t * (T - 2) / t_max) of its first event, or at T - 1 if it has
no event.  The official archives Train.zip and Test.zip are read directly.

    python event_data.py --dir code/data/nmnist --T 8
writes  <dir>/nmnist_ttfs_T8_kernel.npz  with x_train, y_train, x_test, y_test
(arrays of shape (n, 64, 32); flatten in C order to obtain the 2,048 inputs).
"""
from __future__ import annotations

import argparse
import os
import zipfile

import numpy as np

CROP = 32


def read_atis(buf):
    """Events of one N-MNIST .bin file: 5 bytes per event (x, y, polarity bit and 23-bit timestamp)."""
    raw = np.frombuffer(buf, dtype=np.uint8).astype(np.uint32)
    x, y = raw[0::5], raw[1::5]
    p = (raw[2::5] & 128) >> 7
    ts = ((raw[2::5] & 127) << 16) | (raw[3::5] << 8) | raw[4::5]
    for i in np.where(y == 240)[0]:                     # timestamp overflow events
        ts[i:] += 2 ** 13
    return ts, x, y, p


def events_to_ttfs(ts, x, y, p, T):
    img = np.full((2 * CROP, CROP), T - 1, dtype=np.int64)
    valid = (x < CROP) & (y < CROP)
    ts, x, y, p = ts[valid], x[valid], y[valid], p[valid]
    if len(ts) == 0:
        return img
    ts_max = int(ts.max())
    ts_norm = np.zeros(len(ts), dtype=np.int64) if ts_max == 0 else \
        np.floor(ts.astype(np.float64) * (T - 2) / ts_max).astype(np.int64)
    order = np.argsort(ts, kind="stable")
    ts_s, x_s, y_s, p_s = ts_norm[order], x[order].astype(np.int64), y[order].astype(np.int64), p[order].astype(np.int64)
    pix = p_s * (CROP * CROP) + y_s * CROP + x_s
    _, first = np.unique(pix, return_index=True)
    fp = pix[first]
    rows = (fp // (CROP * CROP)) * CROP + (fp % (CROP * CROP)) // CROP
    img[rows, fp % CROP] = ts_s[first]
    return img


def encode_split(zip_path, folder, T):
    xs, ys = [], []
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith(".bin")]
        assert all(n.split("/")[0] == folder and ".." not in n for n in names), "unexpected archive layout"
        for digit in range(10):
            for n in sorted(m for m in names if m.split("/")[1] == str(digit)):
                xs.append(events_to_ttfs(*read_atis(z.read(n)), T))
                ys.append(digit)
    return np.asarray(xs), np.asarray(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, required=True, help="folder with Train.zip and Test.zip")
    ap.add_argument("--T", type=int, required=True)
    args = ap.parse_args()
    x_test, y_test = encode_split(os.path.join(args.dir, "Test.zip"), "Test", args.T)
    x_train, y_train = encode_split(os.path.join(args.dir, "Train.zip"), "Train", args.T)
    out = os.path.join(args.dir, f"nmnist_ttfs_T{args.T}_kernel.npz")
    np.savez_compressed(out, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    hist = np.bincount(x_test.reshape(-1), minlength=args.T) / x_test.size
    print(f"wrote {out}: train {x_train.shape}, test {x_test.shape}; share of inputs per spike time {np.round(hist, 3).tolist()}")


if __name__ == "__main__":
    main()
