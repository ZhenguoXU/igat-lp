"""Train IGAT on an undirected CSV edge list, then inspect a held-out pair."""

import argparse
import csv
import json
from pathlib import Path

from .experiment import fit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, help="CSV with source,target columns")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--epochs", type=int, default=10)
    cli.add_argument(
        "--ablate",
        action="store_true",
        help="Recompute the example score after one incident edge removal at a time",
    )
    args = cli.parse_args()
    if args.input:
        with args.input.open(encoding="utf-8-sig", newline="") as f:
            pairs = [(row["source"], row["target"]) for row in csv.DictReader(f)]
    else:
        pairs = [(i, (i + hop) % 15) for i in range(15) for hop in (1, 2)]
    print(json.dumps(fit(pairs, args.epochs, args.seed, args.ablate), indent=2, allow_nan=False))
