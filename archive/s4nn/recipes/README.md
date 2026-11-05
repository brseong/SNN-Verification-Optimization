# S4NN
The implementation of S4NN presented in "S. R. Kheradpisheh and T. Masquelier, Temporal backpropagation for spiking neural networks with one spike per neuron, International Journal of Neural Systems (2020), doi: 10.1142/S0129065720500276", availbale at: https://www.worldscientific.com/doi/10.1142/S0129065720500276. it is also available on arXiv at https://arxiv.org/abs/1910.09495.

The Python training recipes live in this package. From an editable installation,
run `python -m snnverify.training.s4nn.S4NN` for MNIST or the dataset-specific
module. Data and output weights use the repository's `data/` and `models/`.
The original notebook and pretrained weight fixture are preserved in
[`archive/s4nn`](../../../../archive/s4nn/).
The historical CIFAR recipe is also archived there because its upstream
`cifar10` generator is not bundled in this repository.
  
To run the codes on MNIST dataset, you should first unzip the MNIST.zip file. Then, you should install the python-mnist package. To do so, you can run the following command:

`$ sudo pip install python-mnist`

If you want to run the codes on GPU, you should set GPU=True. Also, you need to install Cupy package to work with GPU. Cupy is already installed on Google CoLab. You can install it on your own machine by the following command:

`$ sudo pip install cupy`

The original pretrained weight matrix is `archive/s4nn/weights_pretrained.npy`.
