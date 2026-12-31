"""Shared helpers for the experiments (search_counts, ablation_cardinality, ties, gpu_enum).
Run from a directory that holds data/ and models/ (the pipelines use scratchpad/run), with PYTHONPATH pointing
here."""
import json
import os

import ttfs_kernel as tk

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
MAIN14 = ["legacy_h200", "legacy_h500", "if_T5_h200", "if_T5_h500", "if_T8_h200", "if_T8_h500",
          "lif09_T8_h200", "lif09_T8_h500", "lif05_T8_h200", "lif05_T8_h500",
          "nm_if_T5_h200", "nm_if_T8_h200", "nm_if_T8_h500", "nm_lif09_T8_h200"]
STAB3 = ["stab2_if_T5_h200", "stab2_h2_if_T8", "stab2_nm_if_T8_h200"]


def load_result(key):
    return json.load(open(os.path.join(RESULTS, f"kernel_{key}.json")))


def load_net_and_inputs(cfg, net_cls=tk.Net):
    """Network and spike-time inputs as in kernel_experiment.py, optionally re-wrapped in a subclass of Net."""
    net = tk.load_net(cfg["net"]) if cfg.get("net") else tk.load_legacy(cfg["legacy_dir"], cfg.get("legacy_T", 5))
    if cfg.get("tie") == "potential":                       # largest potential among tied outputs (potential_rule.py)
        import potential_rule
        assert net_cls is tk.Net, "subclasses of Net implement the index or strict rule only"
        net = potential_rule.wrap(net)
    else:
        if net_cls is not tk.Net:
            net = net_cls(net.W, net.T, net.beta, net.theta)
        net.tie = cfg.get("tie", "index")
    if cfg.get("npz"):
        x, _ = tk.load_npz_times(cfg["npz"], cfg.get("split", "test"))
    else:
        x, _ = tk.load_times(cfg.get("dataset", "mnist"), cfg.get("split", "test"), net.T, cfg.get("raw_dir"))
    return net, x


def ran(x):
    return x is not None and x["verdict"] in ("robust", "not_robust") and not x.get("inherited")
