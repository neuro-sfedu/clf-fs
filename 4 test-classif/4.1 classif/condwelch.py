"""Спектр Уэлча с отбрасыванием загрязнённых окон по каждому каналу."""

from itertools import groupby

import numpy as np
from scipy.signal import periodogram


def direct_signal(segment):
    """Почти горизонтальный участок длиной ≥15 отсчётов или скачок ≥100 мкВ."""
    differences = np.diff(segment).round()
    return np.any(np.abs(differences) >= 100) or any(
        difference == 0 and sum(1 for _ in run) >= 14
        for difference, run in groupby(differences)
    )


def conditional_welch(eeg_uv, sfreq):
    """Возвращает частоты, СПМ и число пригодных окон для каждого канала."""
    window = int(sfreq)
    step = window // 2
    # Как в ep_cutter исходника, окно с правой границей ровно в конце эпохи пропускается.
    starts = range(0, len(eeg_uv) - window, step)
    segments = np.lib.stride_tricks.sliding_window_view(eeg_uv.T, window, axis=1)
    segments = segments[:, list(starts)]
    freq = np.fft.rfftfreq(1024, 1 / sfreq)
    spectra = np.full((eeg_uv.shape[1], len(freq)), np.nan)
    counts = np.zeros(eeg_uv.shape[1], dtype=int)
    for channel, windows in enumerate(segments):
        clean = [segment for segment in windows
                 if np.all(np.isfinite(segment))
                 and np.max(np.abs(segment)) <= 120
                 and not direct_signal(segment)]
        counts[channel] = len(clean)
        if clean:
            _, powers = periodogram(
                clean, fs=sfreq, window="hann", nfft=1024, detrend="constant"
            )
            spectra[channel] = powers.mean(axis=0)
    return freq, spectra, counts
