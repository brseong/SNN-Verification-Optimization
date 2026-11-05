"""Public upstream parity, BN fusion, decoder/silence and exhaustive bound audits."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace, ModuleType
from collections.abc import Iterator

import numpy as np
import pytest
import torch
from spikingjelly.activation_based import functional, layer

from snnverify.models.ettfs import (
    Architecture, Encoding, ETTFSConfig, ETTFSInference, ETTFSNetwork,
    ETTFSNeuron, InferenceMode, NormalizedSynapse, TemporalBatchNorm,
    forward_numpy, first_spikes_numpy, UPSTREAM_COMMIT, Op,
)
from snnverify.paths import PROJECT_ROOT

UPSTREAM = PROJECT_ROOT / "external/ETTFS/Code/CIFAR10"


def upstream_module(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"ettfs_reference_{name}", UPSTREAM / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reference_evaluation_disables_tf32_and_restores_caller_settings() -> None:
    model = ETTFSNetwork(ETTFSConfig((2,), hidden=(3,), classes=2, steps=3))
    observed: list[tuple[bool, bool]] = []

    def observe_arithmetic(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        observed.append((torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32))

    handle = model.operations[1].register_forward_pre_hook(observe_arithmetic)
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        values = torch.tensor([[0, 1]])
        model.eval()(values)
        assert observed[-1] == (False, False)
        assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
        model.train()(values)
        assert observed[-1] == (True, True)
        with pytest.raises(RuntimeError):
            model.eval()(torch.tensor([[0, 1, 2]]))
        assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
    finally:
        handle.remove()
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


@pytest.mark.parametrize("force_last", [False, True])
def test_actual_upstream_neuron_spikes_and_gradients(force_last: bool) -> None:
    original = upstream_module("neurons")
    args = SimpleNamespace(lif_threshold=1.0, lif_beta=2.5, v_th_trainable=0, use_last_fire=force_last)
    reference = original.TTFSIFNode(lif_args=args, step_mode="m").double()
    ours = ETTFSNeuron(1, 2.5).double()
    inputs = torch.tensor([[1., -2, 0.2, 1.3], [0, -2, -0.5, 5], [0, -2, 0.3, -20], [0, -2, 1.1, 20]], dtype=torch.float64).unsqueeze(1)
    left, right = inputs.clone().requires_grad_(), inputs.clone().requires_grad_()
    actual, expected = ours(left, force_last), reference(right)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    weights = torch.arange(1, 5).double().view(4, 1, 1)
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    torch.testing.assert_close(left.grad, right.grad, rtol=1e-12, atol=1e-12)
    assert bool((actual.sum(0) <= 1).all())


def test_ettfs_threshold_equality_same_bin_and_hidden_silence() -> None:
    currents = np.array([[[1., 0.]], [[0., 0.]], [[0., 0.]]])
    spike = first_spikes_numpy(currents, 1, False)
    assert spike[:, 0, 0].tolist() == [1, 0, 0]
    assert spike[:, 0, 1].tolist() == [0, 0, 0]
    assert first_spikes_numpy(currents, 1, True)[-1, 0, 1] == 1
    cfg = ETTFSConfig((1,), hidden=(1,), classes=2, steps=3, training_norm=False, affine=False)
    model = ETTFSNetwork(cfg).eval()
    with torch.no_grad():
        synapses = [op for op in model.operations if isinstance(op, NormalizedSynapse)]
        synapses[0].weight.fill_(1)
        synapses[1].weight.copy_(torch.tensor([[0.], [1.]]))
    value = torch.tensor([[0]])
    spikes = model.spike_sequence(value, InferenceMode.PAPER)
    assert spikes[0, 0].tolist() == [0, 1]
    assert model(value, InferenceMode.PAPER).argmax(1).item() == 1


@pytest.mark.parametrize("space", ["linspace", "logspace"])
def test_upstream_decoder_including_last_bin_ties(space: str) -> None:
    from snnverify.models.ettfs import decoder_weights, WeightSpace
    original = upstream_module("neurons")
    args = SimpleNamespace(weight_space=space, weight_base=3, temperature=0.7)
    reference = original.weight_sum_decoding(args)
    spikes = torch.zeros(8, 3, 4)
    spikes[0, 0, 0] = spikes[7, 1, 1] = spikes[4, 2, 3] = 1
    config = ETTFSConfig((2,), steps=8, weight_space=WeightSpace(space), weight_base=3, temperature=0.7)
    actual = (spikes * decoder_weights(config)[:, None, None]).sum(0)
    torch.testing.assert_close(actual, reference(spikes))
    assert actual.argmax(1)[1] == (0 if space == "linspace" else 1)


def upstream_scnn(args: SimpleNamespace) -> torch.nn.Module:
    # Execute the unchanged upstream class AST, excluding its logging/training
    # imports. The class body and forward are from the pinned source file.
    tree = ast.parse((UPSTREAM / "train_cf10.py").read_text())
    selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in {"create_ttfs_neuron", "CIFAR10Net"}]
    neurons = upstream_module("neurons")
    utils = upstream_module("utils")
    namespace = {"nn": torch.nn, "torch": torch, "layer": layer, "functional": functional,
                 "TTFSIFNode": neurons.TTFSIFNode, "weight_sum_decoding": neurons.weight_sum_decoding,
                 "NormLinear": utils.NormLinear, "NormConv2d": utils.NormConv2d}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(UPSTREAM / "train_cf10.py"), "exec"), namespace)
    return namespace["CIFAR10Net"](args.channels, "if5", args.T, args=args)


def test_scnn6_upstream_full_forward_and_folded_batchnorm() -> None:
    torch.set_num_threads(2)
    torch.manual_seed(17)
    config = ETTFSConfig((3, 32, 32), architecture=Architecture.SCNN6, encoding=Encoding.DIRECT, steps=4, threshold=3, channels=2, weight_base=3)
    args = SimpleNamespace(channels=2, T=4, layer_depth=2, num_class=10, training_norm=1,
                           use_init=1, use_affine=1, lif_threshold=3, lif_beta=2.5,
                           v_th_trainable=0, use_last_fire=1, weight_space="linspace", weight_base=3, temperature=1)
    ours = ETTFSNetwork(config).eval()
    reference = upstream_scnn(args).eval()
    left_synapses = [op for op in ours.operations if isinstance(op, NormalizedSynapse)]
    right_synapses = [op for op in reference.modules() if isinstance(op, (torch.nn.Conv2d, torch.nn.Linear))]
    left_bn = [op.bn for op in ours.operations if isinstance(op, TemporalBatchNorm)]
    right_bn = [op for op in reference.modules() if isinstance(op, torch.nn.BatchNorm2d)]
    assert len(left_synapses) == len(right_synapses) == 6
    with torch.no_grad():
        for left, right in zip(left_synapses, right_synapses):
            right.weight.copy_(left.weight)
            left.scale.uniform_(-1.5, 1.5)
            left.bias.uniform_(-0.3, 0.3)
            right.affine.weight.copy_(left.scale.view_as(right.affine.weight))
            right.affine.bias.copy_(left.bias.view_as(right.affine.bias))
        for left, right in zip(left_bn, right_bn):
            left.running_mean.uniform_(-1, 1)
            left.running_var.uniform_(0.2, 2)
            left.weight.uniform_(-1.5, 1.5)
            left.bias.uniform_(-0.5, 0.5)
            right.load_state_dict(left.state_dict())
        values = torch.randn(2, 3, 32, 32)
        expected = reference(values.unsqueeze(0).expand(config.steps, *values.shape))
        actual = ours(values)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for mode in InferenceMode:
            export = ours.export(mode)
            assert sum(op.kind is Op.CONV for op in export.operations) == 4
            fused = ETTFSInference(export, torch.device("cpu"))
            folded = fused.forward(values)
            torch.testing.assert_close(folded, ours(values, mode).double(), rtol=0, atol=0)
            numpy_logits, _ = forward_numpy(export, values.double().numpy())
            np.testing.assert_array_equal(numpy_logits, folded.numpy())


def test_checkpoint_requires_ettfs_metadata(tmp_path: Path) -> None:
    from snnverify.models.ettfs import load_checkpoint
    path = tmp_path / "s4nn.pt"
    torch.save({"format": "s4nn", "upstream_commit": UPSTREAM_COMMIT}, path)
    with pytest.raises(ValueError, match="S4NN"):
        load_checkpoint(path, torch.device("cpu"))


def toy_perturbations(origin: torch.Tensor, delta: int) -> Iterator[torch.Tensor]:
    import itertools
    flat = origin.flatten().tolist()
    for target in itertools.product(range(4), repeat=len(flat)):
        if sum(abs(int(a) - b) for a, b in zip(flat, target)) <= delta:
            yield torch.tensor(target).view_as(origin)


@pytest.mark.parametrize("mode", list(InferenceMode))
@pytest.mark.parametrize("encoding", list(Encoding))
def test_budgeted_bounds_and_bnb_against_independent_exhaustive(mode: InferenceMode, encoding: Encoding) -> None:
    from snnverify.verification.ettfs_bounds import output_bounds
    from snnverify.verification.ettfs_bnb import verify
    from snnverify.verification.protocol import LIFMethod, LIFVerdict
    torch.set_num_threads(1)
    for seed in range(12):
        torch.manual_seed(seed)
        config = ETTFSConfig((3,), hidden=(4, 3), classes=3, steps=4, threshold=0.5, encoding=encoding, training_norm=False)
        model = ETTFSNetwork(config).eval()
        with torch.no_grad():
            for operation in model.operations:
                if isinstance(operation, NormalizedSynapse):
                    operation.weight.uniform_(-1, 1)
                    operation.bias.uniform_(-0.3, 0.3)
        inference = ETTFSInference(model.export(mode), torch.device("cpu"))
        times = torch.tensor([[0, 1, 2]])
        values = times if encoding is Encoding.TTFS else torch.tensor([[0.9, -0.7, 0.4]])
        # The verifier's DIRECT baseline is all onsets zero.
        if encoding is Encoding.DIRECT:
            times = torch.zeros_like(times)
        exact = []
        scenarios = list(toy_perturbations(times, 2))
        for scenario in scenarios:
            logits, _ = forward_numpy(inference.export, scenario.numpy() if encoding is Encoding.TTFS else values.numpy(), None if encoding is Encoding.TTFS else scenario.numpy())
            exact.append(logits[0])
        oracle = np.asarray(exact)
        baseline = inference.forward(values).argmax(1).item()
        bounds = output_bounds(inference, values, times, torch.ones_like(times, dtype=torch.bool), 2)
        assert np.all(oracle >= bounds.lower_scores.numpy()[0] - 1e-12)
        assert np.all(oracle <= bounds.upper_scores.numpy()[0] + 1e-12)
        oracle_robust = bool(np.all(oracle.argmax(1) == baseline))
        if bounds.proves(baseline):
            assert oracle_robust
        result = verify(inference, values, 2, method=LIFMethod.BNB_COUPLED, original=model, timeout=10, batch_size=4)
        assert result.verdict is (LIFVerdict.ROBUST if oracle_robust else LIFVerdict.NOT_ROBUST)
        if result.witness:
            witness = times.clone().flatten()
            for move in result.witness:
                witness[move.pixel] = move.time
            assert int((witness - times.flatten()).abs().sum()) <= 2


def test_first_convolution_direct_mckp_with_signed_pixels_and_bn_bias() -> None:
    from snnverify.verification.ettfs_bounds import first_affine_bounds
    config = ETTFSConfig((3, 32, 32), architecture=Architecture.SCNN6, encoding=Encoding.DIRECT, steps=4, threshold=3, channels=1)
    torch.manual_seed(28)
    model = ETTFSNetwork(config).eval()
    inference = ETTFSInference(model.export(), torch.device("cpu"))
    values = torch.randn(1, 3, 32, 32)
    times = torch.zeros_like(values, dtype=torch.long)
    mutable = torch.zeros_like(times, dtype=torch.bool)
    mutable.flatten()[[0, 1, 32]] = True
    operation = inference.operations[0]
    lower, upper = first_affine_bounds(inference, values, times, mutable, 2, operation)
    from snnverify.models.ettfs import affine_tensor
    import itertools
    for moves in itertools.product(range(3), repeat=3):
        if sum(moves) > 2:
            continue
        onset = times.clone()
        onset.flatten()[[0, 1, 32]] = torch.tensor(moves)
        exact = affine_tensor(inference.encode(values, onset), operation).cumsum(0)
        assert bool((exact >= lower - 1e-12).all())
        assert bool((exact <= upper + 1e-12).all())


def test_shared_knapsack_never_uses_positive_and_negative_budget_twice() -> None:
    from snnverify.verification.ettfs_bounds import zero_one_knapsack
    costs = torch.tensor([[1], [1]])
    benefits = torch.tensor([[3.0], [4.0]])
    assert zero_one_knapsack(costs, benefits, 1).item() == 4
    assert zero_one_knapsack(costs, benefits, 2).item() == 7


def test_smaller_budget_witness_is_replayed_before_larger_budget_search() -> None:
    from snnverify.verification.ettfs_bnb import verify, TimeMove
    from snnverify.verification.protocol import LIFVerdict
    config = ETTFSConfig((1,), hidden=(1,), classes=2, steps=3, training_norm=False)
    model = ETTFSNetwork(config).eval()
    synapses = [layer for layer in model.operations if isinstance(layer, NormalizedSynapse)]
    with torch.no_grad():
        synapses[0].weight.fill_(1)
        synapses[0].bias.zero_()
        synapses[1].weight.copy_(torch.tensor([[0.], [1.]]))
        synapses[1].bias.copy_(torch.tensor([0.6, 0.]))
    inference = ETTFSInference(model.export(), torch.device("cpu"))
    values = torch.tensor([[0]])
    result = verify(inference, values, 2, original=model, witness_hint=(TimeMove(0, 1, 1),))
    assert result.verdict is LIFVerdict.NOT_ROBUST
    assert result.prediction == 1 and result.witness_prediction == 0
    assert result.bound_calls == 0 and result.exact_forwards == 2
    with pytest.raises(ValueError, match="actual time shift"):
        verify(inference, values, 2, original=model, witness_hint=(TimeMove(0, 1, 2),))


@pytest.mark.parametrize("unlimited", [False, True])
def test_verification_without_timeout_completes_after_long_elapsed_time(
    monkeypatch: pytest.MonkeyPatch, unlimited: bool,
) -> None:
    from snnverify.verification.ettfs_bnb import verify
    from snnverify.verification.protocol import LIFMethod, LIFVerdict

    model = ETTFSNetwork(ETTFSConfig((2,), hidden=(2,), classes=2, steps=3,
                                   training_norm=False, affine=False)).eval()
    with torch.no_grad():
        for operation in model.operations:
            if isinstance(operation, NormalizedSynapse):
                operation.weight.zero_()
                operation.bias.zero_()
    inference = ETTFSInference(model.export(), torch.device("cpu"))
    clock_reads = 0

    def elapsed_clock() -> float:
        nonlocal clock_reads
        clock_reads += 1
        return clock_reads * 1000.0

    monkeypatch.setattr("snnverify.verification.ettfs_bnb.time.monotonic", elapsed_clock)
    result = verify(inference, torch.zeros(1, 2, dtype=torch.long), 2,
                    method=LIFMethod.EXHAUSTIVE, timeout=None if unlimited else 1,
                    original=model, batch_size=2)
    assert result.verdict is (LIFVerdict.ROBUST if unlimited else LIFVerdict.TIMEOUT)
    assert result.completed is unlimited
    assert result.seconds >= 1000
    assert (result.exact_forwards > 1) is unlimited


@pytest.mark.integration
def test_saved_training_checkpoint_can_load_from_another_entrypoint(tmp_path: Path) -> None:
    import json
    import os
    import subprocess
    import sys
    from snnverify.models.ettfs import load_checkpoint
    # Exercises actual CLI serialization, not a fabricated state_dict.
    output = tmp_path / "trained"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "code")
    if not (PROJECT_ROOT / "data/mnist/MNIST/raw/train-images-idx3-ubyte").exists():
        pytest.skip("local MNIST required for checkpoint integration")
    result = subprocess.run([sys.executable, "-m", "snnverify.training.ettfs", "--epochs", "1", "--train-limit", "64", "--output", str(output), "--device", "cpu", "--hidden", "4"], env=env, capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stderr
    model, checkpoint = load_checkpoint(output / "best.pt", torch.device("cpu"))
    assert model.config.hidden == (4,)
    assert json.loads((output / "summary.json").read_text())["completed"]
    # An arithmetic change must not retain an obsolete incumbent score.
    for filename in ("last.pt", "best.pt"):
        saved = torch.load(output / filename, map_location="cpu", weights_only=False)
        saved["best_validation_accuracy"] = 1.0
        torch.save(saved, output / filename)
    resumed = subprocess.run([sys.executable, "-m", "snnverify.training.ettfs", "--epochs", "1", "--train-limit", "64", "--output", str(output), "--device", "cpu", "--hidden", "4", "--resume"], env=env, capture_output=True, text=True, timeout=45)
    assert resumed.returncode == 0, resumed.stderr
    summary = json.loads((output / "summary.json").read_text())
    assert summary["best_validation_accuracy"] < 1.0
    assert summary["training_args"]["evaluation_reference_arithmetic"] == "ieee-float32-v1"


@pytest.mark.integration
def test_cuda_resume_moves_the_active_rng_stream_to_the_new_device() -> None:
    from snnverify.training.ettfs import restore_cuda_rng
    if torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices required for RNG migration")
    with torch.random.fork_rng(devices=[0, 1]):
        with torch.cuda.device(1):
            torch.cuda.manual_seed(731)
        states = [torch.cuda.get_rng_state(index) for index in (0, 1)]
        expected = torch.rand(32, device="cuda:1")
        restore_cuda_rng(states, torch.device("cuda:1"), torch.device("cuda:0"))
        actual = torch.rand(32, device="cuda:0")
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


def test_s4nn_reference_and_ettfs_disagree_at_equality_and_delay() -> None:
    from snnverify.models.if_numpy import forward as s4nn_forward
    from snnverify.verification.if_config import CFG
    from snnverify.datasets.loaders import load_mnist
    cfg = CFG(log_name="s4nn_comparison", subtype="mnist", load_data_func=load_mnist,
              num_steps=4, n_layer_neurons=(1, 1, 2), layer_shapes=((1, 1), (1, 1), (2, 1)))
    s4nn_weights = [np.array([[[100.]]]), np.array([[[0.]], [[101.]]])]
    s4nn_times = []
    assert s4nn_forward(cfg, s4nn_weights, np.array([[0]]), s4nn_times) == 0
    assert s4nn_times[0].tolist() == [3]
    config = ETTFSConfig((1,), hidden=(1,), classes=2, steps=4, threshold=100, training_norm=False, affine=False)
    model = ETTFSNetwork(config).eval()
    with torch.no_grad():
        synapses = [op for op in model.operations if isinstance(op, NormalizedSynapse)]
        synapses[0].weight.fill_(100)
        synapses[1].weight.copy_(torch.tensor([[0.], [101.]]))
    assert model(torch.tensor([[0]])).argmax(1).item() == 1


def test_ttfs_convolution_padding_never_emits_a_time_zero_spike() -> None:
    from snnverify.verification.ettfs_bounds import first_affine_bounds
    from snnverify.models.ettfs import affine_tensor
    import itertools
    config = ETTFSConfig((3, 32, 32), architecture=Architecture.SCNN6, encoding=Encoding.TTFS, steps=4, threshold=3, channels=1)
    torch.manual_seed(31)
    model = ETTFSNetwork(config).eval()
    inference = ETTFSInference(model.export(), torch.device("cpu"))
    times = torch.randint(0, 4, (1, 3, 32, 32))
    mutable = torch.zeros_like(times, dtype=torch.bool)
    mutable.flatten()[[0, 1, 32]] = True
    lower, upper = first_affine_bounds(inference, times, times, mutable, 2, inference.operations[0])
    for moves in itertools.product(range(4), repeat=3):
        if sum(abs(int(times.flatten()[index]) - target) for index, target in zip((0, 1, 32), moves)) > 2:
            continue
        changed = times.clone()
        changed.flatten()[[0, 1, 32]] = torch.tensor(moves)
        exact = affine_tensor(inference.encode(changed), inference.operations[0]).cumsum(0)
        assert bool((exact >= lower - 1e-12).all())
        assert bool((exact <= upper + 1e-12).all())


@pytest.mark.parametrize("convolution", [False, True])
def test_upstream_affine_order_and_amp_current_dtype(convolution: bool) -> None:
    utils = upstream_module("utils")
    config = ETTFSConfig((3,), steps=4, encoding=Encoding.DIRECT)
    args = SimpleNamespace(use_affine=1, use_init=1, training_norm=1)
    shape = (4, 3, 3, 3) if convolution else (4, 3)
    ours = NormalizedSynapse(shape, config, input_layer=True)
    reference = (utils.NormConv2d(T=4, is_input_layer=True, args_norm=args, in_channels=3, out_channels=4, kernel_size=3, padding=1, bias=False) if convolution else utils.NormLinear(T=4, is_input_layer=True, args_norm=args, in_features=3, out_features=4, bias=False))
    with torch.no_grad():
        reference.weight.copy_(ours.weight)
        ours.scale.uniform_(-1, 1)
        ours.bias.uniform_(-0.3, 0.3)
        reference.affine.weight.copy_(ours.scale.view_as(reference.affine.weight))
        reference.affine.bias.copy_(ours.bias.view_as(reference.affine.bias))
    value = torch.randn(4, 2, 3, 8, 8) if convolution else torch.randn(4, 2, 3)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual, expected = ours(value), reference(value)
    assert actual.dtype == expected.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(ours.weight.grad, reference.weight.grad, rtol=1e-6, atol=1e-6)


def test_full_scnn6_bounds_with_pooling_against_finite_pixel_oracle() -> None:
    from snnverify.verification.ettfs_bounds import output_bounds
    import itertools
    torch.set_num_threads(1)
    for seed in range(4):
        torch.manual_seed(seed + 71)
        config = ETTFSConfig((3, 32, 32), architecture=Architecture.SCNN6, encoding=Encoding.DIRECT,
                             steps=4, threshold=0.5, channels=2)
        model = ETTFSNetwork(config).eval()
        with torch.no_grad():
            for operation in model.operations:
                if isinstance(operation, NormalizedSynapse):
                    operation.bias.uniform_(-0.3, 0.3)
        inference = ETTFSInference(model.export(InferenceMode.PAPER), torch.device("cpu"))
        values = torch.randn(1, 3, 32, 32)
        times = torch.zeros_like(values, dtype=torch.long)
        mutable = torch.zeros_like(times, dtype=torch.bool)
        mutable.flatten()[[0, 1, 32]] = True
        bounds = output_bounds(inference, values, times, mutable, 2)
        for moves in itertools.product(range(3), repeat=3):
            if sum(moves) > 2:
                continue
            onset = times.clone()
            onset.flatten()[[0, 1, 32]] = torch.tensor(moves)
            actual = inference.forward(values, onset)
            assert bool((actual >= bounds.lower_scores).all())
            assert bool((actual <= bounds.upper_scores).all())


def test_upstream_scnn6_intermediate_spikes_are_nontrivial_and_match() -> None:
    from spikingjelly.activation_based import neuron
    config = ETTFSConfig((3, 32, 32), architecture=Architecture.SCNN6, encoding=Encoding.DIRECT,
                         steps=4, threshold=0.5, channels=2, affine=False, training_norm=False)
    args = SimpleNamespace(channels=2, T=4, layer_depth=2, num_class=10, training_norm=0,
                           use_init=1, use_affine=0, lif_threshold=0.5, lif_beta=2.5,
                           v_th_trainable=0, use_last_fire=1, weight_space="linspace", weight_base=1, temperature=1)
    torch.manual_seed(39)
    ours = ETTFSNetwork(config).eval()
    reference = upstream_scnn(args).eval()
    left_synapses = [m for m in ours.operations if isinstance(m, NormalizedSynapse)]
    right_synapses = [m for m in reference.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
    with torch.no_grad():
        for left, right in zip(left_synapses, right_synapses):
            right.weight.copy_(left.weight)
    actual_spikes: list[torch.Tensor] = []
    reference_spikes: list[torch.Tensor] = []

    def record_actual(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        actual_spikes.append(output.detach().clone())

    def record_reference(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        reference_spikes.append(output.detach().clone())

    handles = [m.register_forward_hook(record_actual) for m in ours.modules() if isinstance(m, ETTFSNeuron)]
    handles += [m.register_forward_hook(record_reference) for m in reference.modules() if isinstance(m, neuron.SimpleIFNode)]
    try:
        values = torch.randn(2, 3, 32, 32)
        with torch.no_grad():
            actual = ours(values)
            expected = reference(values.unsqueeze(0).expand(4, *values.shape))
        assert len(actual_spikes) == len(reference_spikes) == 6
        assert sum(int(s[:-1].sum()) for s in actual_spikes) > 100
        for left, right in zip(actual_spikes, reference_spikes):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        for handle in handles:
            handle.remove()


def test_paper_inference_distinguishes_last_bin_spike_from_silence() -> None:
    config = ETTFSConfig((2,), hidden=(2,), classes=2, steps=3, training_norm=False)
    model = ETTFSNetwork(config).eval()
    with torch.no_grad():
        synapses = [op for op in model.operations if isinstance(op, NormalizedSynapse)]
        synapses[0].weight.zero_()
        synapses[0].bias.fill_(0.34)
        synapses[1].weight.copy_(torch.tensor([[0., 0.], [0.55, 0.55]]))
        synapses[1].bias.zero_()
    values = torch.tensor([[0, 0]])
    assert model(values, InferenceMode.REFERENCE).argmax(1).item() == 0
    assert model(values, InferenceMode.PAPER).argmax(1).item() == 1
    fused = ETTFSInference(model.export(InferenceMode.PAPER), torch.device("cpu"))
    np_logits, _ = forward_numpy(fused.export, values.numpy())
    assert np_logits.argmax(1).item() == 1
    assert fused.forward(values).argmax(1).item() == 1


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA needed for compiled training audit")
def test_compiled_neuron_same_spikes_and_temporal_gradients() -> None:
    from snnverify.models.ettfs import NeuronExecution
    device = torch.device("cuda:5" if torch.cuda.device_count() > 5 else "cuda:0")
    eager = ETTFSNeuron(3, 2.5).to(device)
    compiled = ETTFSNeuron(3, 2.5, execution=NeuronExecution.COMPILED).to(device)
    torch.manual_seed(42)
    for shape in ((8, 4, 7, 8, 8), (8, 3, 11)):
        currents = torch.randn(shape, device=device)
        currents[0].flatten()[0] = 3
        time_weights = torch.linspace(3, 0, 8, device=device).view((-1,) + (1,) * (currents.ndim - 1))
        upstream_grad = time_weights * torch.randn_like(currents)
        for force in (True, False):
            left = currents.clone().requires_grad_()
            right = currents.clone().requires_grad_()
            a, b = eager(left, force), compiled(right, force)
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            (a * upstream_grad).sum().backward()
            (b * upstream_grad).sum().backward()
            assert float(left.grad.abs().max()) > 1e-3
            torch.testing.assert_close(left.grad, right.grad, rtol=1e-5, atol=1e-5)
        with torch.no_grad():
            torch.testing.assert_close(eager(currents), compiled(currents), rtol=0, atol=0)


def _convsmall_budget2_scenarios(times: torch.Tensor, steps: int) -> Iterator[torch.Tensor]:
    """Every clipped TTFS input-time vector within L1 distance two."""
    import itertools
    flat = times.flatten()
    yield times.clone()
    singles = [(pixel, target) for pixel in range(flat.numel()) for target in range(steps)
               if 1 <= abs(int(flat[pixel]) - target) <= 2]
    for pixel, target in singles:
        changed = flat.clone()
        changed[pixel] = target
        yield changed.view_as(times)
    for first, second in itertools.combinations(range(flat.numel()), 2):
        for a, b in itertools.product((-1, 1), repeat=2):
            ta, tb = int(flat[first]) + a, int(flat[second]) + b
            if 0 <= ta < steps and 0 <= tb < steps:
                changed = flat.clone()
                changed[first], changed[second] = ta, tb
                yield changed.view_as(times)


@pytest.mark.parametrize("mode", list(InferenceMode))
def test_convsmall_strided_conv_forward_bounds_and_bnb_against_exhaustive(mode: InferenceMode) -> None:
    from snnverify.verification.ettfs_bounds import output_bounds
    from snnverify.verification.ettfs_bnb import verify
    from snnverify.verification.protocol import LIFMethod, LIFVerdict
    torch.set_num_threads(1)
    steps = 4
    checked_both = set()
    for seed in range(6):
        torch.manual_seed(seed)
        config = ETTFSConfig((1, 6, 6), hidden=(4,), classes=3, steps=steps, threshold=0.5,
                             architecture=Architecture.CONVSMALL, channels=2, training_norm=False)
        model = ETTFSNetwork(config).eval()
        with torch.no_grad():
            for operation in model.operations:
                if isinstance(operation, NormalizedSynapse):
                    operation.weight.uniform_(-1, 1)
                    operation.bias.uniform_(-0.2, 0.2)
        inference = ETTFSInference(model.export(mode), torch.device("cpu"))
        conv = [op for op in inference.operations if op.kind is Op.CONV]
        assert [(tuple(op.weight.shape), op.stride, op.padding) for op in conv] == [((2, 1, 4, 4), 2, 1), ((4, 2, 4, 4), 2, 1)]
        times = torch.randint(0, steps, (1, 1, 6, 6))
        reference = model(times.float(), mode).double()
        fused = inference.forward(times)
        numpy_logits, _ = forward_numpy(inference.export, times.numpy())
        assert torch.allclose(reference, fused, atol=1e-6)
        assert np.allclose(numpy_logits, fused.numpy(), atol=1e-12)
        scenarios = torch.stack(list(_convsmall_budget2_scenarios(times, steps)))[:, 0]
        oracle = torch.cat([inference.forward(chunk) for chunk in scenarios.split(512)])
        baseline = int(fused.argmax(1))
        bounds = output_bounds(inference, times, times, torch.ones_like(times, dtype=torch.bool), 2)
        assert bool((oracle >= bounds.lower_scores - 1e-12).all())
        assert bool((oracle <= bounds.upper_scores + 1e-12).all())
        oracle_robust = bool((oracle.argmax(1) == baseline).all())
        if bounds.proves(baseline):
            assert oracle_robust
        result = verify(inference, times, 2, method=LIFMethod.BNB_COUPLED, original=model, timeout=60, batch_size=64)
        assert result.verdict is (LIFVerdict.ROBUST if oracle_robust else LIFVerdict.NOT_ROBUST)
        assert sum(result.prunes_by_depth.values()) == sum(result.prunes_by_budget.values()) == result.prunes
        assert sum(result.bound_calls_by_depth.values()) == sum(result.bound_calls_by_budget.values()) == result.bound_calls
        assert all(result.prunes_by_depth.get(d, 0) <= calls for d, calls in result.bound_calls_by_depth.items())
        assert result.root_certified == (result.prunes_by_depth.get(0, 0) == 1) == bounds.proves(baseline)
        if result.root_certified:
            assert result.nodes == 1 and result.bound_calls == 1
        assert result.nodes >= result.bound_calls and result.max_depth <= 2
        checked_both.add(oracle_robust)
    assert checked_both == {True, False}
