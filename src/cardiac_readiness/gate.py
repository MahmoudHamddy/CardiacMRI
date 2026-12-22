"""Deployment gate: should a candidate model replace the baseline?"""
import numpy as np


def threshold_gate(change_by_condition, clean_margin=0.005, condition_margin=0.01):
    """The rule used in runs 2 and 3.

    change_by_condition: dict condition -> (candidate mean Dice - baseline mean Dice); must include 'clean'.
    Approve only if clean Dice drops by at most clean_margin and no condition drops by more than condition_margin.
    """
    clean_ok = change_by_condition['clean'] >= -clean_margin
    worse = [c for c, d in change_by_condition.items() if d < -condition_margin]
    if clean_ok and not worse: return 'DEPLOY', []
    return 'HOLD', (['clean performance dropped'] if not clean_ok else []) + [f'worse on {c}' for c in worse]


def bootstrap_diff_ci(candidate, baseline, groups=None, n_boot=2000, ci=95, seed=0):
    """Confidence interval for mean(candidate - baseline) of paired per-volume scores.

    groups: optional patient id per volume, so that both frames of a patient are resampled together.
    Added after run 3 as a better basis for the gate than a fixed margin; not yet used in the notebooks.
    """
    d = np.asarray(candidate, float) - np.asarray(baseline, float); rng = np.random.default_rng(seed)
    if groups is None: groups = np.arange(len(d))
    groups = np.asarray(groups); ids = np.unique(groups); by_id = {g: d[groups == g] for g in ids}
    means = [np.concatenate([by_id[g] for g in rng.choice(ids, len(ids))]).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(means, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return float(d.mean()), float(lo), float(hi)


def bootstrap_gate(candidate_clean, baseline_clean, groups=None, clean_margin=0.005, **kw):
    """Hold only when the clean-scan drop is larger than clean_margin with confidence (upper CI bound below -clean_margin)."""
    mean, lo, hi = bootstrap_diff_ci(candidate_clean, baseline_clean, groups, **kw)
    return ('HOLD' if hi < -clean_margin else 'DEPLOY'), (mean, lo, hi)
