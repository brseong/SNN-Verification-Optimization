"""Layer-wise tightness statistics of ETTFS shared-budget bounds (root node).

For each verified sample this compares, per spike layer:
  * the bound's spike-time interval [earliest, latest] at budget delta,
  * the empirical spike-time range over perturbations (exhaustive for delta=1,
    random budget-exhausting perturbations for delta>=2: an inner estimate),
  * how many (neuron, time) membrane intervals straddle the threshold.

Usage: python -m snnverify.experiments.ettfs_bound_stats --mode reference --device cuda:0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from snnverify.models.ettfs import ETTFSInference, Op, affine_tensor, load_fused, load_checkpoint
from snnverify.paths import ETTFS_MODEL_ROOT
from snnverify.training.ettfs import DatasetName, load_training_data
from snnverify.verification.ettfs_bounds import affine_cumulative_bounds, first_affine_bounds, spike_times_bounds

MODEL = ETTFS_MODEL_ROOT / "ettfs_cifar10_scnn6_q8"


@torch.no_grad()
def layer_bounds(inf: ETTFSInference, values: torch.Tensor, budget: int, coupled: bool):
    """Replicates output_bounds at the root, returning per-spike-layer data."""
    steps = inf.config.steps
    times = torch.zeros_like(values, dtype=torch.long)
    mutable = torch.ones_like(values, dtype=torch.bool)
    first, out = True, []
    lower = upper = torch.empty(0)
    for op in inf.operations:
        if op.kind is Op.FLATTEN:
            lower, upper = lower.flatten(2), upper.flatten(2)
        elif op.kind in (Op.LINEAR, Op.CONV):
            if first and coupled:
                lower, upper = first_affine_bounds(inf, values, times, mutable, budget, op)
            elif first:
                grid = torch.arange(steps, device=values.device).view((-1,) + (1,) * values.ndim)
                a = (grid - budget + 1).clamp_min(0) * values.double()  # every pixel delayed by budget
                b = (grid + 1) * values.double()
                lower, upper = affine_cumulative_bounds(torch.minimum(a, b), torch.maximum(a, b), op)
            else:
                lower, upper = affine_cumulative_bounds(lower, upper, op)
            first = False
        elif op.kind is Op.SPIKE:
            straddle = ((lower < inf.config.threshold) & (upper >= inf.config.threshold)).float().mean().item()
            earliest, latest = spike_times_bounds(lower, upper, inf.config.threshold, inf.export.force_last)
            out.append(dict(earliest=earliest[0], latest=latest[0], straddle=straddle))
            grid = torch.arange(steps, device=values.device).view((-1,) + (1,) * earliest.ndim)
            lower, upper = (grid >= latest).double(), (grid >= earliest).double()
        elif op.kind is Op.POOL:
            t, b = lower.shape[:2]
            shape = (t, b, lower.shape[2], lower.shape[3] // 2, lower.shape[4] // 2)
            lower = F.avg_pool2d(lower.flatten(0, 1), 2).view(shape)
            upper = F.avg_pool2d(upper.flatten(0, 1), 2).view(shape)
    return out


@torch.no_grad()
def exact_times(inf: ETTFSInference, values: torch.Tensor, onset: torch.Tensor):
    """Exact per-layer first-spike times (T = silent) and output scores."""
    steps = inf.config.steps
    result = inf.encode(values, onset)
    layers = []
    for op in inf.operations:
        if op.kind in (Op.LINEAR, Op.CONV):
            result = affine_tensor(result, op)
        elif op.kind is Op.SPIKE:
            crossing = result.cumsum(0) >= inf.config.threshold
            t = torch.where(crossing.any(0), crossing.long().argmax(0), steps)
            if inf.export.force_last:
                t = t.clamp_max(steps - 1)
            layers.append(t)
            grid = torch.arange(steps, device=t.device).view((-1,) + (1,) * t.ndim)
            result = (grid == t).double()
        elif op.kind is Op.FLATTEN:
            result = result.flatten(2)
        elif op.kind is Op.POOL:
            t_, b = result.shape[:2]
            result = F.avg_pool2d(result.flatten(0, 1), 2).view(t_, b, result.shape[2], result.shape[3] // 2, result.shape[4] // 2)
    return layers, (result * inf.decoder[:, None, None]).sum(0)


def perturbations(n_pixels: int, budget: int, steps: int, samples: int, gen: torch.Generator):
    """delta=1: all single delays. delta>=2: random splits that spend the full budget."""
    if budget == 1:
        return [[(p, 1)] for p in range(n_pixels)]
    out = []
    for _ in range(samples):
        remaining, moves, used = budget, [], set()
        while remaining > 0:
            d = int(torch.randint(1, min(remaining, steps - 1) + 1, (1,), generator=gen))
            p = int(torch.randint(n_pixels, (1,), generator=gen))
            if p in used:
                continue
            used.add(p); moves.append((p, d)); remaining -= d
        out.append(moves)
    return out


@torch.no_grad()
def empirical(inf, values, budget, samples, batch, gen):
    n = values[0].numel()
    clean, clean_scores = exact_times(inf, values, torch.zeros_like(values, dtype=torch.long))
    lo = [t[0].clone() for t in clean]
    hi = [t[0].clone() for t in clean]
    pred = int(clean_scores.argmax(1))
    worst_margin = float("inf")
    moves = perturbations(n, budget, inf.config.steps, samples, gen)
    for start in range(0, len(moves), batch):
        chunk = moves[start:start + batch]
        onset = torch.zeros((len(chunk), *values.shape[1:]), dtype=torch.long, device=values.device)
        for row, mv in enumerate(chunk):
            for p, d in mv:
                onset[row].view(-1)[p] = d
        layers, scores = exact_times(inf, values.expand(len(chunk), *values.shape[1:]), onset)
        for i, t in enumerate(layers):
            lo[i] = torch.minimum(lo[i], t.min(0).values)
            hi[i] = torch.maximum(hi[i], t.max(0).values)
        others = scores.clone(); others[:, pred] = -float("inf")
        worst_margin = min(worst_margin, float((scores[:, pred] - others.max(1).values).min()))
    return clean, lo, hi, pred, worst_margin, len(moves)


def summarize(bound, clean, lo, hi, steps):
    e, l = bound["earliest"], bound["latest"]
    width, true_width = (l - e).double(), (hi - lo).double()
    return dict(
        neurons=int(e.numel()),
        straddle_frac=bound["straddle"],
        bound_fixed_frac=float((e == l).double().mean()),
        bound_width_mean=float(width.mean()),
        bound_full_span_frac=float(((e == 0) & (l >= steps - 1)).double().mean()),
        empirical_moved_frac=float((hi != lo).double().mean()),
        empirical_width_mean=float(true_width.mean()),
        slack_mean=float((width - true_width).mean()),
        sound=bool(((e <= lo) & (hi <= l)).all()),
        clean_silent_frac=float((clean >= steps - 1).double().mean()),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="reference")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--deltas", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--samples", type=int, default=2048, help="random perturbations for delta>=2")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    dev = torch.device(args.device)
    inf = load_fused(MODEL / "verification" / f"fused_{args.mode}.pt", dev)
    _, saved = load_checkpoint(MODEL / "best.pt", torch.device("cpu"))
    model_cfg = inf.config
    _, _, test, _ = load_training_data(DatasetName(saved["dataset"]), model_cfg)
    rows = [json.loads(line) for line in open(MODEL / "verification" / "results.jsonl")]
    ids = sorted({r["sample_id"] for r in rows if r["mode"] == args.mode})
    gen = torch.Generator().manual_seed(0)
    with args.out.open("w") as sink:
        for sid in ids:
            values = test[sid][0].unsqueeze(0).to(dev)
            for delta in args.deltas:
                clean, lo, hi, pred, margin, count = empirical(inf, values, delta, args.samples, args.batch, gen)
                record = dict(mode=args.mode, sample_id=sid, delta=delta, prediction=pred,
                              empirical_kind="exhaustive" if delta == 1 else f"random{count}",
                              empirical_worst_margin=margin, layers={})
                for coupled in (True, False):
                    bounds = layer_bounds(inf, values, delta, coupled)
                    key = "coupled" if coupled else "uncoupled"
                    record["layers"][key] = [summarize(b, c[0], lo_i, hi_i, model_cfg.steps)
                                             for b, c, lo_i, hi_i in zip(bounds, clean, lo, hi)]
                    o = bounds[-1]
                    scores = torch.cat([inf.decoder, torch.zeros(1, device=dev, dtype=inf.decoder.dtype)])
                    low, up = scores[o["latest"]], scores[o["earliest"]]
                    others = up.clone(); others[pred] = -float("inf")
                    record[f"{key}_bound_margin"] = float(low[pred] - others.max())
                sink.write(json.dumps(record) + "\n"); sink.flush()
                print(sid, delta, record["coupled_bound_margin"], margin, flush=True)


if __name__ == "__main__":
    main()
