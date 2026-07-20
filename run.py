#!/usr/bin/env python3
"""
Run the CEF pipeline on a scan-pairs CSV.

Default paths are repo-relative (see the ``data/`` directory).  Override any
argument from the command line as needed.

Examples
--------
# Default run (all CPUs):
python run.py

# Different cohort:
python run.py --scan-pairs data/scan_pairs/sts.csv \
              --ecdf data/ecdfs/sts-ecdf.npz \
              --output data/results/sts

# Tune ARI parameters:
python run.py --tdp-threshold 0.8 --tau 0.2 --connectivity 18

# Dry run — check paths without processing:
python run.py --dry-run
"""

import argparse
import sys
from pathlib import Path

import cef


def parse_args():
    p = argparse.ArgumentParser(
        description="Run the CEF pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--scan-pairs",    default="data/scan_pairs/scan_pairs.csv")
    p.add_argument("--ecdf",          default="data/ecdfs/reference_ecdf.npz")
    p.add_argument("--output",        default="data/results/")
    p.add_argument("--masks-dir",     default=None,  help="Directory of pre-computed foreground masks (optional)")
    p.add_argument("--tumor-label",   default=2,     type=int)
    p.add_argument("--tdp-threshold", default=0.9,   type=float)
    p.add_argument("--tau",           default=0.1,   type=float, help="Cluster-forming significance level for ARI")
    p.add_argument("--connectivity",  default=26,    type=int, choices=[6, 18, 26])
    p.add_argument("--pval-mode",     default="two-sided", choices=["two-sided", "progression", "response"])
    p.add_argument("--n-jobs",        default=-1,    type=int, help="Parallel workers (-1 = all CPUs)")
    p.add_argument("--batch-size",    default=50,    type=int, help="Pairs per R call")
    p.add_argument("--no-save-tdp",   action="store_true",    help="Skip saving TDP map NIfTIs")
    p.add_argument("--overwrite",     action="store_true",    help="Reprocess pairs that already have a summary CSV")
    p.add_argument("--dry-run",       action="store_true",    help="Check paths and print config without processing")
    return p.parse_args()


def main():
    args = parse_args()

    scan_pairs = Path(args.scan_pairs)
    ecdf       = Path(args.ecdf)
    output     = Path(args.output)

    # --- Path checks ---
    ok = True
    for label, path in [("scan-pairs", scan_pairs), ("ecdf", ecdf)]:
        if not path.exists():
            print(f"[error] {label} not found: {path}")
            ok = False

    if not ok:
        sys.exit(1)

    print("CEF pipeline")
    print(f"  scan-pairs    : {scan_pairs}  ({sum(1 for _ in open(scan_pairs)) - 1} pairs)")
    print(f"  ecdf          : {ecdf}")
    print(f"  output        : {output}")
    print(f"  masks-dir     : {args.masks_dir or 'None (Otsu fallback)'}")
    print(f"  tumor-label   : {args.tumor_label}")
    print(f"  tdp-threshold : {args.tdp_threshold}")
    print(f"  tau           : {args.tau}")
    print(f"  connectivity  : {args.connectivity}")
    print(f"  pval-mode     : {args.pval_mode}")
    print(f"  n-jobs        : {args.n_jobs}")
    print(f"  batch-size    : {args.batch_size}")
    print(f"  save-tdp      : {not args.no_save_tdp}")
    print(f"  overwrite     : {args.overwrite}")

    if args.dry_run:
        print("\nDry run — exiting without processing.")
        return

    cef.process_dataset(
        scan_pairs_csv=scan_pairs,
        ecdf_path=ecdf,
        output_dir=output,
        masks_dir=args.masks_dir,
        tumor_label=args.tumor_label,
        tdp_threshold=args.tdp_threshold,
        tau=args.tau,
        connectivity=args.connectivity,
        pval_mode=args.pval_mode,
        save_tdp=not args.no_save_tdp,
        n_jobs=args.n_jobs,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
