"""Select a historical IF experiment protocol without guessing script names."""
from __future__ import annotations

import argparse
from enum import StrEnum
import sys


class IFSuite(StrEnum):
    WIDTH = "width"
    BUDGET = "budget"
    FMNIST = "fmnist"
    CIFAR = "cifar"
    CLEB = "cleb"
    CLEB_SCALING = "cleb-scaling"
    SPARSITY = "sparsity"
    INPUT_STATISTICS = "input-statistics"


def main() -> None:
    parser = argparse.ArgumentParser(description="Historical IF paper protocols.")
    parser.add_argument("suite", type=IFSuite, choices=list(IFSuite))
    args = parser.parse_args(sys.argv[1:2])
    original = sys.argv
    try:
        sys.argv = [f"snnverify if-paper {args.suite.value}", *original[2:]]
        match args.suite:
            case IFSuite.WIDTH:
                from snnverify.experiments.if_paper.width import main as run
            case IFSuite.BUDGET:
                from snnverify.experiments.if_paper.budget import main as run
            case IFSuite.FMNIST:
                from snnverify.experiments.if_paper.fmnist import main as run
            case IFSuite.CIFAR:
                from snnverify.experiments.if_paper.cifar import main as run
            case IFSuite.CLEB:
                from snnverify.experiments.if_paper.cleb import main as run
            case IFSuite.CLEB_SCALING:
                from snnverify.experiments.if_paper.cleb_scaling import main as run
            case IFSuite.SPARSITY:
                from snnverify.experiments.if_paper.sparsity import main as run
            case IFSuite.INPUT_STATISTICS:
                from snnverify.experiments.if_paper.input_statistics import main as run
            case _:
                raise ValueError(args.suite)
        if args.suite in {IFSuite.WIDTH, IFSuite.BUDGET, IFSuite.FMNIST, IFSuite.CIFAR}:
            argparse.ArgumentParser(description=run.__doc__).parse_args()
        run()
    finally:
        sys.argv = original


if __name__ == "__main__":
    main()
