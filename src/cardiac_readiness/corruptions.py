"""Simulated MRI image problems, used as training augmentation and as test conditions.

All functions take one 2D slice with intensities in [0, 1] and return a slice of the same shape.
"""
import cv2
import numpy as np


def rician(x, sigma, rng):
    """Rician noise: magnitude MRI noise (Gaussian noise on the real and imaginary channels)."""
    return np.clip(np.sqrt((x + rng.normal(0, sigma, x.shape)) ** 2 + rng.normal(0, sigma, x.shape) ** 2), 0, 1)


def bias_field(x, strength=0.4):
    """Smooth multiplicative intensity change, like coil sensitivity."""
    h, w = x.shape; yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    return np.clip(x * (1 + strength * (np.sin(np.pi * xx) * np.cos(0.7 * np.pi * yy) - 0.5)), 0, 1)


def ghosting(x, phase=0.5, every=4, axis=0, lines=None):
    """Phase error on every n-th k-space line (or on the given lines) along one axis.

    A phase error on every n-th line creates copies of the image shifted by 1/n of its size, the way
    inconsistent k-space lines from breathing or arrhythmia create ghost copies of the heart.
    """
    F = np.fft.fft2(x); idx = np.arange(0, x.shape[axis], every) if lines is None else lines
    if axis == 0: F[idx, :] *= np.exp(1j * phase * np.pi)
    else: F[:, idx] *= np.exp(1j * phase * np.pi)
    return np.clip(np.abs(np.fft.ifft2(F)), 0, 1)


def low_res(x, f=2):
    """Lower in-plane resolution: downsample by f, then upsample back."""
    h, w = x.shape
    return cv2.resize(cv2.resize(x.astype(np.float32), (w // f, h // f), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)


def mri_augment(x, rng):
    """Run-2 augmentation ('robust_fixed'): noise, ghosting on every 4th row only, bias field."""
    if rng.random() < 0.4: x = rician(x, rng.uniform(0.005, 0.06), rng)
    if rng.random() < 0.25: x = ghosting(x, rng.uniform(0.15, 0.5), 4)
    if rng.random() < 0.25: x = bias_field(x, rng.uniform(0.1, 0.4))
    return x.astype(np.float32)


GHOST_SPACINGS = (2, 4, 5, 6, 7, 8)  # spacing 3 is held out on purpose, to test generalization


def mri_augment_random(x, rng):
    """Run-3 augmentation ('robust_random'): random ghost spacing (never 3) or random lines, random strength, rows only."""
    if rng.random() < 0.4: x = rician(x, rng.uniform(0.005, 0.06), rng)
    if rng.random() < 0.35:
        if rng.random() < 0.7: x = ghosting(x, rng.uniform(0.15, 0.8), int(rng.choice(GHOST_SPACINGS)))
        else: x = ghosting(x, rng.uniform(0.15, 0.8), lines=np.flatnonzero(rng.random(x.shape[0]) < rng.uniform(0.05, 0.3)))
    if rng.random() < 0.25: x = bias_field(x, rng.uniform(0.1, 0.4))
    return x.astype(np.float32)


# Test conditions used in run 3. 'unseen' = stronger than, or different from, anything used in training.
CONDITIONS = {
    'clean': None,
    'noise_low': lambda x, r: rician(x, 0.03, r),
    'noise_high_unseen': lambda x, r: rician(x, 0.08, r),
    'bias_field': lambda x, r: bias_field(x),
    'ghost_every4': lambda x, r: ghosting(x, 0.5, 4),
    'ghost_every3_unseen': lambda x, r: ghosting(x, 0.7, 3),
    'ghost_cols_unseen': lambda x, r: ghosting(x, 0.5, 4, axis=1),
    'low_res': lambda x, r: low_res(x),
    'gamma_dark': lambda x, r: x ** 1.6,
    'gamma_bright': lambda x, r: x ** 0.6,
}


def apply_to_volume(vol, condition, rng):
    """Apply a condition (a name from CONDITIONS, or a function) slice by slice to an (H, W, D) volume."""
    tf = CONDITIONS[condition] if isinstance(condition, str) else condition
    return vol if tf is None else np.stack([tf(vol[..., z], rng) for z in range(vol.shape[2])], -1)
