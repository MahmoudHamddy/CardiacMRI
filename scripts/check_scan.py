"""Check NIfTI cardiac MRI volumes for periodic ghosting before segmentation.

Usage:
    python scripts/check_scan.py path/to/volume.nii.gz [more.nii.gz ...] [--threshold 0.0442]

The default threshold comes from clean ACDC validation volumes (run 3). For other scanners or protocols,
calibrate a new one on known-clean scans with cardiac_readiness.calibrate_threshold.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from cardiac_readiness import RUN3_THRESHOLD, ghost_score_volume  # noqa: E402


def load_normalized(path):
    import nibabel as nib
    x = nib.load(path).get_fdata().astype(np.float32)
    if x.ndim == 2: x = x[..., None]
    lo, hi = np.percentile(x, [1, 99]); return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)  # same scaling as the notebooks


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0]); ap.add_argument('paths', nargs='+'); ap.add_argument('--threshold', type=float, default=RUN3_THRESHOLD)
    a = ap.parse_args(); flagged = 0
    for p in a.paths:
        s = ghost_score_volume(load_normalized(p)); bad = s > a.threshold; flagged += bad
        print(f"{'GHOSTING' if bad else 'ok':9s} score {s:.4f}  {p}")
    print(f'{flagged} of {len(a.paths)} volumes flagged (threshold {a.threshold:.4f})')


if __name__ == '__main__': main()
