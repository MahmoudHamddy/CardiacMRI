"""Metrics, clinical measures and the label-free plausibility check.

Labels: 0 background, 1 RV, 2 myocardium, 3 LV. vox = voxel volume in mL.
"""
import cv2
import numpy as np

RV, MYO, LV = 1, 2, 3
MYO_DENSITY = 1.05  # g/mL


def dice(gt, pred, k):
    """Dice of class k; NaN when the class is absent from both."""
    a, b = gt == k, pred == k; s = a.sum() + b.sum()
    return np.nan if s == 0 else 2 * (a & b).sum() / s


def clinical(seg_by_frame, vox):
    """EDV, ESV, EF and myocardial mass from the segmentations of the frames of one patient.

    ED is the frame with the largest LV volume and ES the frame with the smallest.
    """
    lv = {f: (s == LV).sum() * vox for f, s in seg_by_frame.items()}; ed, es = max(lv, key=lv.get), min(lv, key=lv.get)
    return dict(EDV=lv[ed], ESV=lv[es], EF=100 * (lv[ed] - lv[es]) / max(lv[ed], 1e-6), myo_mass=(seg_by_frame[ed] == MYO).sum() * vox * MYO_DENSITY)


def plausibility(pred, vox, lv_range=(5, 450), min_myo=20, min_rv=5, min_enclosed=0.6):
    """Anatomical sanity check on a predicted volume. Returns a list of reasons (empty = plausible)."""
    lv, myo, rv = [(pred == k).sum() * vox for k in (LV, MYO, RV)]
    lvm = (pred == LV).astype(np.uint8); ring = (cv2.dilate(lvm, np.ones((3, 3), np.uint8)) - lvm) > 0
    enclosed = (ring & (pred == MYO)).sum() / max(ring.sum(), 1)  # share of the LV border that touches myocardium
    checks = [('LV volume implausible', not lv_range[0] <= lv <= lv_range[1]), ('myocardium missing', myo < min_myo),
              ('RV missing', rv < min_rv), ('LV not enclosed', enclosed < min_enclosed)]
    return [why for why, bad in checks if bad]


def catch_rates(failed, flagged):
    """Share of failures that were flagged (caught) and share of good results that were flagged (false alarms), in %."""
    failed, flagged = np.asarray(failed, bool), np.asarray(flagged, bool)
    caught = 100 * flagged[failed].mean() if failed.any() else np.nan
    false_alarm = 100 * flagged[~failed].mean() if (~failed).any() else np.nan
    return caught, false_alarm
