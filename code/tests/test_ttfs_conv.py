import torch

from snnverify.models.convolution import (
    ConvDeepLIFNetwork,
    ConvGeometry,
    ConvLIFNetwork,
    conv_deep_s4nn_forward,
    conv_s4nn_forward,
    s4nn_conv_deep_step,
    s4nn_conv_step,
)


def test_conv_if_shapes_and_finite_update():
    geometry = ConvGeometry(1, 8, 8, 3, 3, 2)
    inputs = torch.randint(0, 5, (4, 64))
    kernel = torch.rand(3, 1, 3, 3) * 5
    output_weight = torch.rand(4, geometry.hidden_features) * 50
    hidden, output, patches = conv_s4nn_forward(
        inputs, kernel, output_weight, geometry, 5, 100
    )
    assert hidden.shape == (4, 3, 9)
    assert output.shape == (4, 4)
    assert patches.shape == (4, 9, 9)
    s4nn_conv_step(
        inputs, torch.tensor([0, 1, 2, 3]), hidden, output, patches,
        kernel, output_weight, 5, 3, 0.01, 0.01, 1e-6,
    )
    assert torch.isfinite(kernel).all()
    assert torch.isfinite(output_weight).all()


def test_conv_lif_shared_kernel_receives_gradient():
    geometry = ConvGeometry(1, 8, 8, 3, 3, 2)
    model = ConvLIFNetwork(geometry, 4)
    hidden, output = model(torch.rand(4, 64) * 1.85 + 0.15)
    assert hidden.times.shape == (4, geometry.hidden_features)
    assert output.times.shape == (4, 4)
    output.times.sum().backward()
    assert model.conv.weight.grad is not None
    assert model.output.weight.grad is not None
    assert torch.isfinite(model.conv.weight.grad).all()


def test_if_terminal_tie_decodes_class_zero():
    geometry = ConvGeometry(1, 4, 4, 1, 2, 2)
    inputs = torch.full((2, 16), 4, dtype=torch.long)
    kernel = torch.zeros(1, 1, 2, 2)
    output_weight = torch.zeros(3, geometry.hidden_features)
    _, output, _ = conv_s4nn_forward(inputs, kernel, output_weight, geometry, 5, 100)
    assert (output == 4).all()
    assert output.argmin(1).tolist() == [0, 0]


def test_deep_conv_if_and_lif_paths():
    geometry = ConvGeometry(1, 8, 8, 2, 3, 2)
    inputs = torch.randint(0, 8, (3, 64))
    kernel = torch.rand(2, 1, 3, 3) * 5
    dense = [torch.rand(7, geometry.hidden_features) * 50,
             torch.rand(4, 7) * 50]
    firing_times, patches = conv_deep_s4nn_forward(
        inputs, kernel, dense, geometry, 8, 100
    )
    assert [tuple(value.shape) for value in firing_times] == [(3, 18), (3, 7), (3, 4)]
    s4nn_conv_deep_step(
        torch.tensor([0, 1, 2]), firing_times, patches, kernel, dense,
        geometry, 8, 3, 0.01, 0.01, 1e-6,
    )
    assert all(torch.isfinite(value).all() for value in [kernel, *dense])

    model = ConvDeepLIFNetwork(geometry, 4, dense_hidden=[7])
    results = model(torch.rand(3, 64) * 1.85 + 0.15)
    assert [tuple(value.times.shape) for value in results] == [(3, 18), (3, 7), (3, 4)]
    results[-1].times.sum().backward()
    assert model.conv.weight.grad is not None
    assert all(layer.weight.grad is not None for layer in model.dense)
