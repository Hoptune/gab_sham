#!/usr/bin/env python3
"""Stage 2 CLI: Train SHAMe MLP emulators (2x200 for w_p/xi_0, 3x200 for DeltaSigma/xi_2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gab_sham import SHAMeEmulatorSuite, TrainingSet


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SHAMe MLP emulators from a TrainingSet .npz.")
    parser.add_argument("--dataset", type=Path, required=True, help="Input TrainingSet .npz path.")
    parser.add_argument("--output", type=Path, required=True, help="Output SHAMeEmulatorSuite .npz path.")
    parser.add_argument("--max-iter", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = TrainingSet.load_npz(args.dataset)
    suite, metrics = SHAMeEmulatorSuite.train_from_dataset(
        dataset=dataset,
        max_iter=args.max_iter,
        learning_rate=args.lr,
        seed=args.seed,
    )
    suite.save_npz(args.output)
    print("Emulator validation metrics:")
    print(json.dumps(metrics, indent=2))
    print(f"Saved emulator suite to {args.output}")


if __name__ == "__main__":
    main()
