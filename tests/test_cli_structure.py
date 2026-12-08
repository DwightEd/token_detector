"""Regression checks for the experiment CLI split."""

import argparse
from pathlib import Path

from experiments import run, transfer_cli


def test_transfer_parser_registration_matches_top_level():
    outer = argparse.ArgumentParser()
    transfer_cli.add_transfer_parser(outer.add_subparsers(dest="stage", required=True))
    expected = outer.parse_args(["transfer", "inventory-relation-source", "--prepared", "p", "--protocol", "c", "--output", "o"])
    actual = run.parser().parse_args(["transfer", "inventory-relation-source", "--prepared", "p", "--protocol", "c", "--output", "o"])
    assert vars(actual) == vars(expected)
    assert actual.prepared == [Path("p")]


def test_main_delegates_transfer_without_changing_arguments(monkeypatch):
    got = []
    monkeypatch.setattr(run, "run_transfer", lambda args, command: got.append((args, command)))
    monkeypatch.setattr("sys.argv", ["r4-experiment", "transfer", "inventory-relation-source", "--prepared", "p", "--protocol", "c", "--output", "o"])
    run.main()
    assert len(got) == 1
    args, command = got[0]
    assert args.stage == "transfer" and args.transfer_stage == "inventory-relation-source"
    assert args.protocol == Path("c") and args.output == Path("o")
    assert isinstance(command, argparse.ArgumentParser)
