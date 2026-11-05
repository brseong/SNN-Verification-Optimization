"""Public command dispatcher; each command has exactly one implementation."""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from enum import StrEnum
import sys


class Command(StrEnum):
    LIF = "lif"
    IF = "if"
    LEGACY_IF = "legacy-if"
    IF_CROSS = "legacy-if-cross"
    IF_PAPER = "legacy-if-paper"
    TRAIN_ETTFS = "train-ettfs"
    VERIFY_ETTFS = "verify-ettfs"
    ETTFS_SUITE = "ettfs-suite"
    TRAIN = "train"
    CONV = "conv"
    TRAIN_MATRIX = "train-matrix"
    TRAIN_QUEUE = "train-queue"
    CHECKPOINTS = "checkpoints"
    AGGREGATE = "aggregate"
    ASSETS = "assets"
    AUDIT_LIF = "audit-lif"
    LEGACY_IF_FILTER = "legacy-if-filter"


def entrypoint(command: Command) -> Callable[[], None]:
    match command:
        case Command.LIF:
            from snnverify.experiments.lif import main
        case Command.IF:
            from snnverify.experiments.ettfs import main
        case Command.LEGACY_IF:
            from snnverify.experiments.if_verify import main
        case Command.IF_CROSS:
            from snnverify.experiments.if_cross_dataset import main
        case Command.IF_PAPER:
            from snnverify.experiments.if_paper.__main__ import main
        case Command.TRAIN_ETTFS:
            from snnverify.training.ettfs import main
        case Command.VERIFY_ETTFS:
            from snnverify.experiments.ettfs import main
        case Command.ETTFS_SUITE:
            from snnverify.training.ettfs_suite import main
        case Command.TRAIN:
            from snnverify.training.lif import main
        case Command.CONV:
            from snnverify.training.convolution import main
        case Command.TRAIN_MATRIX:
            from snnverify.training.matrix import main
        case Command.TRAIN_QUEUE:
            from snnverify.training.queue import main
        case Command.CHECKPOINTS:
            from snnverify.experiments.checkpoints import main
        case Command.AGGREGATE:
            from snnverify.experiments.aggregate import main
        case Command.ASSETS:
            from snnverify.datasets.assets import main
        case Command.AUDIT_LIF:
            from snnverify.experiments.audits.lif_bounds import main
        case Command.LEGACY_IF_FILTER:
            from snnverify.experiments.audits.if_filter import main
        case _:
            raise ValueError(f"unsupported command: {command}")
    return main


def main(argv: Sequence[str] | None = None) -> None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="TTFS training, formal verification, and paper experiments.",
        epilog="Use snnverify COMMAND --help for command-specific options.",
    )
    parser.add_argument("command", type=Command, choices=list(Command))
    args = parser.parse_args(arguments[:1])
    original = sys.argv
    try:
        sys.argv = [f"snnverify {args.command.value}", *arguments[1:]]
        entrypoint(args.command)()
    finally:
        sys.argv = original


if __name__ == "__main__":
    main()
