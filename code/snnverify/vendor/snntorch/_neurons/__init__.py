###############################################################
# When adding new neurons, update the following:              #
# i) create neuron in snntorch/_neurons/your_neuron.py        #
# ii) utils.py: reset(); _layer_check(), _layer_reset() etc.  #
# iii) neurons_dict in backprop.py,                           #
# iv) update __neuron__ & import below                        #
# v) unit tests in tests/test_snntorch.py                     #
# vi) update docs: snntorch.rst                               #
###############################################################

__neuron__ = [
    "alpha",
    "lapicque",
    "leaky",
    "leakyparallel",
    "rleaky",
    "rsynaptic",
    "synaptic",
    "sconv2dlstm",
    "slstm",
]

from snnverify.vendor.snntorch._neurons.neurons import SpikingNeuron
from snnverify.vendor.snntorch._neurons.neurons import LIF
from snnverify.vendor.snntorch._neurons.alpha import Alpha
from snnverify.vendor.snntorch._neurons.lapicque import Lapicque
from snnverify.vendor.snntorch._neurons.leaky import Leaky
from snnverify.vendor.snntorch._neurons.synaptic import Synaptic

from snnverify.vendor.snntorch._neurons.rleaky import RLeaky
from snnverify.vendor.snntorch._neurons.rsynaptic import RSynaptic

from snnverify.vendor.snntorch._neurons.sconv2dlstm import SConv2dLSTM
from snnverify.vendor.snntorch._neurons.slstm import SLSTM

from snnverify.vendor.snntorch._neurons.leakyparallel import LeakyParallel
