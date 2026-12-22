"""Robustness tests, label-free failure checks and a deployment gate for cardiac MRI segmentation."""
from .corruptions import CONDITIONS, apply_to_volume, bias_field, ghosting, low_res, mri_augment, mri_augment_random, rician
from .ghost_detector import RUN3_THRESHOLD, calibrate_threshold, ghost_score_slice, ghost_score_volume
from .checks import catch_rates, clinical, dice, plausibility
from .gate import bootstrap_diff_ci, bootstrap_gate, threshold_gate

__version__ = '0.1.0'
