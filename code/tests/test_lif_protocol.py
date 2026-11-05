"""Regression tests for the manifest LIF data protocol and LIF-CLEB."""
from __future__ import annotations

from snnverify.paths import LIF_MANIFEST

import inspect
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from snnverify.models.lif_torch import GoeltzLIFNetwork
from snnverify.verification.lif_bnb import LIFModelSpec, LIFThreatSpec, LIFVerifyConfig, verify_lif_ttfs
from snnverify.verification.lif_cleb import canonical_perturbation_batches, lif_cleb
from snnverify.datasets.lif import _stratified_validation_indices, bins_to_times
import snnverify.training.matrix as lif_training_matrix
from snnverify.experiments.lif import (
    _fixed_sample_ids, _suite_values, append_jsonl, audit_results, parse_args,
    read_rows,
)
from snnverify.verification.protocol import LIFBackend, LIFMethod, LIFVerdict, SampleProtocol, Suite
from snnverify.experiments.aggregate import aggregate
from snnverify.training.lif import _cpu_cuda_rng_states
from snnverify.models.lif_numpy import LIFLayerForwardResult, lif_ttfs_forward_batch


def rows_from_batches(batches):
    return np.concatenate([times for times, _ in batches], axis=0)


class LIFProtocolTests(unittest.TestCase):
    def test_cli_modes_are_enums_after_argument_parsing(self) -> None:
        with patch.object(sys, "argv", [
            "lif_bnb_experiments.py", "--suite", "cleb", "--backend", "torch",
            "--sample-protocol", "paired",
        ]):
            args = parse_args()
        self.assertIs(args.suite, Suite.CLEB)
        self.assertIs(args.backend, LIFBackend.TORCH)
        self.assertIs(args.sample_protocol, SampleProtocol.PAIRED)

    def test_training_stage_is_enum_after_argument_parsing(self) -> None:
        with patch.object(sys, "argv", ["lif_training_matrix.py", "--mode", "screen"]):
            args = lif_training_matrix.parse_args()
        self.assertIs(args.mode, lif_training_matrix.TrainingMode.SCREEN)
        self.assertEqual(
            lif_training_matrix.run_name(
                lif_training_matrix.TrainingMode.SCREEN, "mnist", 5, [100],
                0.005, 0.1, 0.0,
            ),
            "lif_screen_mnist_q5_h100_lr0p005_xi0p1_noise0",
        )

    def test_jsonl_resume_converts_external_choices_to_enums(self) -> None:
        row = {
            "suite": Suite.CLEB, "method": LIFMethod.LIF_CLEB,
            "sample_protocol": SampleProtocol.LIF,
            "backend": LIFBackend.NUMPY,
            "result": {"verdict": LIFVerdict.ROBUST},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            append_jsonl(path, row)
            serialized = json.loads(path.read_text())
            self.assertEqual(serialized["method"], "lif_cleb")
            self.assertEqual(serialized["result"]["verdict"], "robust")
            resumed = read_rows(path)[0]
        self.assertIs(resumed["suite"], Suite.CLEB)
        self.assertIs(resumed["method"], LIFMethod.LIF_CLEB)
        self.assertIs(resumed["sample_protocol"], SampleProtocol.LIF)
        self.assertIs(resumed["backend"], LIFBackend.NUMPY)
        self.assertIs(resumed["result"]["verdict"], LIFVerdict.ROBUST)

    def test_repeat_aggregate_reads_saved_enum_values(self) -> None:
        row = {
            "job_id": "cleb:toy:sample-1", "suite": Suite.CLEB,
            "method": LIFMethod.LIF_CLEB,
            "sample_protocol": SampleProtocol.LIF,
            "backend": LIFBackend.NUMPY,
            "dataset": "toy", "architecture": [2], "delta": 1,
            "split": "test", "sample_id": 1,
            "checkpoint_sha256": "abc",
            "result": {"verdict": LIFVerdict.ROBUST, "elapsed_s": 0.25},
        }
        manifest = {
            "physical_cores": [4], "suites": ["cleb"], "backend": "numpy",
            "status": "provisional", "checkpoint_sha256": "abc",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            append_jsonl(root / "cleb_numpy_lif.jsonl", row)
            summary = aggregate(root, manifest)
        self.assertEqual(summary["audit"]["jobs_seen"], 1)
        self.assertEqual(summary["audit"]["decisive_verdict_conflicts"], 0)
        self.assertIs(summary["jobs"][0]["consensus_verdict"], LIFVerdict.ROBUST)
        json.dumps(summary)

    def test_config_rejects_unconverted_external_strings(self) -> None:
        with self.assertRaises(ValueError):
            LIFVerifyConfig(method="exhaustive")

    def test_list_valued_suite_has_no_fixed_sample_ids(self) -> None:
        manifest = {"suites": {
            Suite.CROSS_DATASET: [{"dataset": "mnist"}],
            Suite.PER_SAMPLE: {"sample_ids": [7, 11]},
        }}
        self.assertIsNone(_fixed_sample_ids(manifest, Suite.CROSS_DATASET))
        self.assertEqual(_fixed_sample_ids(manifest, Suite.PER_SAMPLE), [7, 11])
        self.assertEqual(_suite_values(manifest, Suite.CROSS_DATASET, [50]), [50])
        self.assertEqual(_suite_values(manifest, Suite.PER_SAMPLE, [50]), [50])

    def test_resume_rng_states_are_cpu_byte_tensors(self) -> None:
        states = _cpu_cuda_rng_states([torch.arange(8, dtype=torch.int64)])
        self.assertEqual(len(states), 1)
        self.assertEqual(states[0].device.type, "cpu")
        self.assertEqual(states[0].dtype, torch.uint8)

    def test_result_audit_counts_false_robust(self) -> None:
        common = {
            "dataset": "toy", "architecture": [2], "delta": 1,
            "split": "test", "sample_id": 7,
            "sample_protocol": SampleProtocol.LIF,
            "dataset_hash_matches": True, "split_hash_matches": True,
        }
        rows = [
            {**common, "method": LIFMethod.EXHAUSTIVE,
             "result": {"verdict": LIFVerdict.NOT_ROBUST}},
            {**common, "method": LIFMethod.BNB_COUPLED,
             "result": {"verdict": LIFVerdict.ROBUST}},
        ]
        audit = audit_results(rows)
        self.assertEqual(audit["oracle_groups"], 1)
        self.assertEqual(audit["false_robust"], 1)
        self.assertEqual(audit["verdict_disagreements"], 1)

    def test_fallback_search_does_not_read_test_accuracy(self) -> None:
        source = inspect.getsource(lif_training_matrix.stage_commands)
        self.assertIn('["validation"]["accuracy"]', source)
        self.assertNotIn('["test"]["accuracy"]', source)

    def test_finite_near_tie_is_numerical_unknown(self) -> None:
        model = LIFModelSpec(
            (np.asarray([[3.0], [3.0 + 1e-10]], dtype=np.float64),),
            input_min=0.0, input_max=1.0, inference_deadline=10.0,
        )
        result = verify_lif_ttfs(
            model, np.asarray([0.5]), LIFThreatSpec(1, 0.1, 0.0, 1.0),
            LIFVerifyConfig(method=LIFMethod.EXHAUSTIVE, numerical_tolerance=1e-9),
        )
        self.assertIs(result.verdict, LIFVerdict.NUMERICAL_UNKNOWN)
        cleb = lif_cleb(
            model, np.asarray([0.5]), LIFThreatSpec(1, 0.1, 0.0, 1.0),
            numerical_tolerance=1e-9,
        )
        self.assertIs(cleb.verdict, LIFVerdict.NUMERICAL_UNKNOWN)

    def test_if_bins_are_mapped_affinely_and_no_event_stays_active(self) -> None:
        bins = np.asarray([[0, 1, 4], [4, 4, 2]], dtype=np.uint8)
        times = bins_to_times(bins, 5, 0.15, 2.0)
        np.testing.assert_allclose(times[0], [0.15, 0.6125, 2.0])
        np.testing.assert_allclose(times[1], [2.0, 2.0, 1.075])
        self.assertTrue(np.isfinite(times).all())

    def test_stratified_validation_split_is_deterministic(self) -> None:
        labels = np.repeat(np.arange(4), 20)
        first = _stratified_validation_indices(labels, 0.1, 42)
        second = _stratified_validation_indices(labels, 0.1, 42)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(first), 8)
        self.assertEqual(CounterLike(labels[first]), {0: 2, 1: 2, 2: 2, 3: 2})

    def test_paper_manifest_separates_q_and_deadline(self) -> None:
        manifest = json.loads(LIF_MANIFEST.read_text())
        self.assertEqual(manifest["global"]["deadline"], 10.0)
        self.assertEqual(manifest["datasets"]["fmnist"]["num_time_levels"], 256)
        self.assertIn("smt", manifest["excluded"])
        self.assertEqual(manifest["status"], "provisional_pending_soundness_audit")
        self.assertFalse(manifest["legacy_smoke_checkpoint"]["final_tables"])

    def test_canonical_batches_equal_bruteforce_for_delta_one_and_two(self) -> None:
        baseline = np.asarray([0.0, 0.5, 1.0])
        for delta in (1, 2):
            with self.subTest(delta=delta):
                threat = LIFThreatSpec(delta, 0.5, 0.0, 1.0)
                actual = rows_from_batches(
                    canonical_perturbation_batches(baseline, threat, batch_size=2)
                )
                actual_set = {tuple(row) for row in actual}
                expected = set()
                for shifts in itertools.product(range(-delta, delta + 1), repeat=3):
                    if sum(abs(value) for value in shifts) <= delta:
                        expected.add(tuple(np.clip(
                            baseline + 0.5 * np.asarray(shifts), 0.0, 1.0
                        )))
                self.assertEqual(actual_set, expected)
                self.assertEqual(len(actual), len(expected))

    def test_multihidden_cleb_matches_exhaustive_and_exact_extrema(self) -> None:
        baseline = np.asarray([0.1, 0.5, 0.9])
        weights = (
            np.asarray([[3.0, 2.0, 1.0], [1.5, 2.7, 1.9], [2.2, -0.2, 2.1]]),
            np.asarray([[2.8, 1.2, 0.7], [0.8, 2.6, 1.5]]),
            np.asarray([[2.5, 1.0], [1.0, 2.5]]),
        )
        model = LIFModelSpec(
            weights, input_min=0.0, input_max=1.0,
            inference_deadline=10.0, num_time_levels=3,
        )
        threat = LIFThreatSpec(2, 0.5, 0.0, 1.0)
        cleb = lif_cleb(model, baseline, threat, batch_size=3, timeout_s=30.0)
        exhaustive = verify_lif_ttfs(
            model, baseline, threat,
            LIFVerifyConfig(method=LIFMethod.EXHAUSTIVE,
                            timeout_s=30.0, exact_batch_size=3),
        )
        self.assertTrue(cleb.enumeration_complete)
        self.assertEqual(cleb.verdict, exhaustive.verdict)

        candidates = rows_from_batches(
            canonical_perturbation_batches(baseline, threat, batch_size=100)
        )
        layers: list[LIFLayerForwardResult] = []
        lif_ttfs_forward_batch(
            weights, candidates, no_spike_time=model.no_spike_time,
            layer_results_return=layers,
        )
        for exact, bound in zip(layers, cleb.layers):
            np.testing.assert_allclose(bound.minimum_time, exact.times.min(axis=0))
            np.testing.assert_allclose(bound.maximum_time, exact.times.max(axis=0))
            np.testing.assert_array_equal(bound.possibly_spiked, exact.spiked.any(axis=0))
            np.testing.assert_array_equal(bound.always_spiked, exact.spiked.all(axis=0))

    def test_random_small_networks_have_no_false_robust(self) -> None:
        for seed in range(10):
            with self.subTest(seed=seed):
                rng = np.random.default_rng(seed)
                weights = (
                    rng.normal(1.3, 1.0, size=(3, 3)),
                    rng.normal(1.5, 0.9, size=(3, 3)),
                    rng.normal(1.6, 0.8, size=(2, 3)),
                )
                baseline = rng.choice([0.0, 0.5, 1.0], size=3)
                model = LIFModelSpec(
                    weights, input_min=0.0, input_max=1.0,
                    inference_deadline=10.0, num_time_levels=3,
                )
                threat = LIFThreatSpec(2, 0.5, 0.0, 1.0)
                oracle = verify_lif_ttfs(
                    model, baseline, threat,
                    LIFVerifyConfig(method=LIFMethod.EXHAUSTIVE, timeout_s=30.0),
                )
                verified = verify_lif_ttfs(
                    model, baseline, threat,
                    LIFVerifyConfig(
                        method=LIFMethod.BNB_COUPLED_CACHE, bound_every=1,
                        timeout_s=30.0, time_step=0.05, min_time_step=0.05,
                    ),
                )
                self.assertEqual(verified.verdict, oracle.verdict)

    def test_random_multilayer_numpy_torch_analytical_forward_agree(self) -> None:
        rng = np.random.default_rng(7)
        weights = (
            rng.normal(1.0, 1.0, size=(4, 5)),
            rng.normal(1.2, 0.8, size=(3, 4)),
            rng.normal(1.4, 0.7, size=(2, 3)),
        )
        inputs = rng.uniform(0.15, 2.0, size=(8, 5))
        numpy_layers: list[LIFLayerForwardResult] = []
        numpy_prediction = lif_ttfs_forward_batch(
            weights, inputs, no_spike_time=10.0,
            layer_results_return=numpy_layers,
        )
        model = GoeltzLIFNetwork([5, 4, 3, 2], no_spike_time=10.0).double()
        with torch.no_grad():
            for layer, weight in zip(model.layers, weights):
                layer.weight.copy_(torch.as_tensor(weight, dtype=torch.float64))
            torch_layers = model(torch.as_tensor(inputs, dtype=torch.float64))
        for numpy_layer, torch_layer in zip(numpy_layers, torch_layers):
            np.testing.assert_array_equal(numpy_layer.spiked, torch_layer.spiked.numpy())
            np.testing.assert_allclose(
                numpy_layer.times, torch_layer.times.numpy(), rtol=1e-9, atol=1e-9
            )
        np.testing.assert_array_equal(
            numpy_prediction, torch_layers[-1].times.argmin(dim=1).numpy()
        )


def CounterLike(values: np.ndarray) -> dict[int, int]:
    unique, counts = np.unique(values, return_counts=True)
    return {int(key): int(value) for key, value in zip(unique, counts)}


if __name__ == "__main__":
    unittest.main(verbosity=2)
