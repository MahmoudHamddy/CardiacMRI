import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from cardiac_readiness import (CONDITIONS, apply_to_volume, bootstrap_diff_ci, bootstrap_gate, catch_rates, clinical, dice, ghost_score_volume,  # noqa: E402
                               ghosting, mri_augment, mri_augment_random, plausibility, threshold_gate)


def synthetic_slice(rng, S=192):
    """Smooth background plus bright blobs: a rough stand-in for an MRI slice."""
    y = cv2.GaussianBlur(rng.random((S, S)).astype(np.float32), (0, 0), 6); y = (y - y.min()) / (y.max() - y.min()) * 0.4
    for _ in range(6): cv2.circle(y, tuple(int(v) for v in rng.integers(40, 150, 2)), int(rng.integers(8, 30)), float(rng.uniform(.5, 1)), -1)
    return np.clip(cv2.GaussianBlur(y, (0, 0), 1.5), 0, 1)


def synthetic_heart(S=96, lv_r=15, myo_w=5, rv_shift=24):
    """Label map with an LV disc, a myocardium ring around it and an RV disc beside it."""
    yy, xx = np.mgrid[0:S, 0:S]; c = S // 2; d = np.hypot(yy - c, xx - c); seg = np.zeros((S, S), np.int64)
    seg[np.hypot(yy - c, xx - c - rv_shift) < 12] = 1; seg[d < lv_r + myo_w] = 2; seg[d < lv_r] = 3
    return seg


@pytest.fixture
def vol():
    rng = np.random.default_rng(0); return np.stack([synthetic_slice(rng) for _ in range(6)], -1)


def test_corruptions_keep_shape_and_range(vol):
    r = np.random.default_rng(1); x = vol[..., 0]
    for name in CONDITIONS:
        out = apply_to_volume(vol, name, r); assert out.shape == vol.shape and out.min() >= 0 and out.max() <= 1 + 1e-6, name
    for _ in range(30):
        for aug in (mri_augment, mri_augment_random): o = aug(x, r); assert o.shape == x.shape and o.dtype == np.float32


def test_ghosting_with_zero_phase_changes_nothing(vol):
    x = vol[..., 0]; assert np.allclose(ghosting(x, phase=0.0, every=3), x, atol=1e-5)


def test_ghost_detector_separates_clean_from_ghosting(vol):
    r = np.random.default_rng(2); clean = ghost_score_volume(vol)
    assert ghost_score_volume(apply_to_volume(vol, 'noise_high_unseen', r)) < 0.044
    for name in ('ghost_every4', 'ghost_every3_unseen', 'ghost_cols_unseen'):
        assert ghost_score_volume(apply_to_volume(vol, name, r)) > 3 * max(clean, 0.01), name


def test_dice():
    a = synthetic_heart(); assert dice(a, a, 3) == 1.0 and np.isnan(dice(np.zeros_like(a), np.zeros_like(a), 3))
    assert dice(a, np.where(a == 3, 0, a), 3) == 0.0


def test_clinical_ef():
    ed, es = synthetic_heart(lv_r=15), synthetic_heart(lv_r=10); c = clinical({'ed': ed, 'es': es}, vox=1.0)
    assert c['EDV'] == (ed == 3).sum() and c['ESV'] == (es == 3).sum()
    assert c['EF'] == pytest.approx(100 * (c['EDV'] - c['ESV']) / c['EDV']) and c['myo_mass'] == pytest.approx((ed == 2).sum() * 1.05)


def test_plausibility():
    seg = synthetic_heart(); vox = 0.05  # mL per voxel, chosen so the volumes fall in realistic ranges
    assert plausibility(seg, vox) == []
    assert 'RV missing' in plausibility(np.where(seg == 1, 0, seg), vox)
    assert 'LV not enclosed' in plausibility(np.where(seg == 2, 0, seg), vox)  # an LV without its muscle ring


def test_catch_rates():
    caught, fa = catch_rates([1, 1, 0, 0], [1, 0, 1, 0]); assert caught == 50 and fa == 50


def test_threshold_gate_matches_run3():
    assert threshold_gate({'clean': -0.002, 'ghost_every4': 0.409})[0] == 'DEPLOY'
    decision, why = threshold_gate({'clean': -0.006, 'ghost_every4': 0.405}); assert decision == 'HOLD' and why == ['clean performance dropped']
    assert threshold_gate({'clean': 0.0, 'gamma_bright': -0.02}) == ('HOLD', ['worse on gamma_bright'])


def test_bootstrap():
    rng = np.random.default_rng(0); base = rng.uniform(0.85, 0.95, 100)
    m, lo, hi = bootstrap_diff_ci(base + 0.01, base); assert lo == pytest.approx(0.01) and hi == pytest.approx(0.01)
    noisy = base - 0.004 + rng.normal(0, 0.03, 100); assert bootstrap_gate(noisy, base, groups=np.repeat(np.arange(50), 2))[0] == 'DEPLOY'  # small drop within noise
    assert bootstrap_gate(base - 0.05, base)[0] == 'HOLD'
