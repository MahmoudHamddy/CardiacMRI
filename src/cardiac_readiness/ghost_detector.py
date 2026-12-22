"""Label-free k-space ghosting detector for the input image.

A phase error on every n-th k-space line adds copies of the image shifted by 1/n of its size. Those copies
appear as peaks in the image's autocorrelation (the inverse FFT of the power spectrum) at shifts k*N/n.
The score measures how far the autocorrelation at those shifts rises above nearby shifts, for n = 2..8,
along both axes. No training and no labels are needed.

Limitation: it targets periodic ghosting. Irregular, real motion ghosting is less regular and may score lower.
"""
import numpy as np

RUN3_THRESHOLD = 0.0442  # 99th percentile of clean ACDC validation volumes in run 3; recalibrate for new data


def autocorrelation(x):
    """Normalized 2D autocorrelation of a slice (value 1 at zero shift)."""
    x = x - x.mean(); ac = np.real(np.fft.ifft2(np.abs(np.fft.fft2(x)) ** 2))
    return ac / max(ac[0, 0], 1e-9)


def ghost_score_slice(x, spacings=range(2, 9)):
    """Ghosting score of one 2D slice: the strongest mean peak height over spacings and axes."""
    ac = autocorrelation(x); best = 0.0
    for prof in (ac[:, 0], ac[0, :]):
        N = len(prof)
        for n in spacings:
            pk = []
            for k in range(1, n):
                i = int(round(k * N / n)); near = prof[np.r_[np.arange(i - 9, i - 3), np.arange(i + 4, i + 10)] % N]
                pk.append(prof[np.arange(i - 1, i + 2) % N].max() - np.median(near))
            best = max(best, float(np.mean(pk)))
    return best


def ghost_score_volume(vol, q=90):
    """Volume score: the q-th percentile of slice scores of an (H, W, D) volume."""
    return float(np.percentile([ghost_score_slice(vol[..., z]) for z in range(vol.shape[2])], q))


def calibrate_threshold(clean_volumes, q=99):
    """Alarm level from clean volumes only (never from the test set)."""
    return float(np.percentile([ghost_score_volume(v) for v in clean_volumes], q))
