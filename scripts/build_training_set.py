#!/usr/bin/env python3
"""Stage 1 CLI: Precompute b_1 and build a SHAMe GC+GGL emulator training dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
import h5py
import numpy as np

from gab_sham import (
    BOSS_2305_BOUNDS,
    BOSS_SAMPLES,
    SHAMeModel,
    SubhaloCatalog,
    default_boss_rp_bins,
    generate_training_set,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SHAMe emulator training dataset.")
    parser.add_argument("--catalog", type=Path, required=True, help="Input SubhaloCatalog HDF5 path.")
    parser.add_argument("--dm-particles", type=Path, required=True, help="HDF5 with dataset 'pos' (N_dm, 3).")
    parser.add_argument("--output", type=Path, required=True, help="Output TrainingSet .npz path.")
    parser.add_argument("--sample", type=str, default="LOWZ_L2", choices=list(BOSS_SAMPLES.keys()))
    parser.add_argument("--n-samples", type=int, default=10000, help="Number of LHS parameter points.")
    parser.add_argument("--n-realizations", type=int, default=2, help="Realizations averaged per point.")
    parser.add_argument("--ngrid-b1", type=int, default=256, help="Mesh resolution for Paranjape+2018 b_1.")
    parser.add_argument("--include-multipoles", action="store_true", help="Also compute xi_0 and xi_2.")
    parser.add_argument("--nthreads", type=int, default=4, help="Corrfunc threads.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = BOSS_SAMPLES[args.sample]
    cat = SubhaloCatalog.load_hdf5(args.catalog)
    with h5py.File(args.dm_particles, "r") as f:
        dm_pos = f["pos"][:]

    if cat.b1 is None:
        print(f"Computing Paranjape+2018 individual bias b_1 on {args.ngrid_b1}^3 mesh...")
        cat = cat.with_individual_bias(dm_pos, ngrid=args.ngrid_b1)

    model = SHAMeModel(cat)
    rp_bins = default_boss_rp_bins()

    def _progress(done: int, total: int) -> None:
        if done % max(1, total // 20) == 0 or done == total:
            print(f"[{done}/{total}] SHAMe mock evaluations complete")

    dataset = generate_training_set(
        shame_model=model,
        dm_positions=dm_pos,
        number_density=cfg.number_density,
        rp_bins=rp_bins,
        pi_max=cfg.pi_max,
        bounds=BOSS_2305_BOUNDS,
        n_samples=args.n_samples,
        n_realizations=args.n_realizations,
        include_multipoles=args.include_multipoles,
        nthreads=args.nthreads,
        seed=args.seed,
        progress_callback=_progress,
    )
    dataset.save_npz(args.output)
    print(f"Saved training dataset to {args.output}")


if __name__ == "__main__":
    main()
