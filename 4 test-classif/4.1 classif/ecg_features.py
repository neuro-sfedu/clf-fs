"""Извлечение трёх ЭКГ-признаков из исходного ecg_utils.py."""

import numpy as np


class ECGFeatureExtractor:
    """fit/transform для ЭКГ-эпох. RR в мс для RMSSD и в с для индекса Баевского."""

    def __init__(self, sfreq=256):
        if not np.isfinite(sfreq) or sfreq <= 0:
            raise ValueError("Частота дискретизации ЭКГ должна быть положительной")
        self.sfreq = sfreq

    def fit(self, X, y=None):
        return self

    def get_feature_names_out(self):
        return np.array(["mean_HR", "RMSSD", "Baevsky"])

    def transform(self, X):
        import neurokit2 as nk

        epochs = np.asarray(X, dtype=float)
        if epochs.ndim != 2 or not epochs.size:
            raise ValueError("Нужен массив ЭКГ (эпоха, время)")
        result = np.full((len(epochs), 3), np.nan)
        for index, signal in enumerate(epochs):
            if not np.all(np.isfinite(signal)) or len(signal) < 3 * self.sfreq or not np.ptp(signal):
                continue
            # NeuroKit ожидает очищенный сигнал. Исходная реализация пропускала очистку.
            cleaned = nk.ecg_clean(signal, sampling_rate=self.sfreq)
            peaks = nk.ecg_findpeaks(cleaned, sampling_rate=self.sfreq)["ECG_R_Peaks"]
            if len(peaks) >= 3:
                result[index] = self.features_from_rr(np.diff(peaks) * 1000 / self.sfreq)
        return result

    @staticmethod
    def features_from_rr(rr_ms):
        rr_ms = np.asarray(rr_ms, dtype=float)
        if rr_ms.ndim != 1 or len(rr_ms) < 2 or not np.all(np.isfinite(rr_ms) & (rr_ms > 0)):
            return np.full(3, np.nan)
        mean_hr = np.mean(60000 / rr_ms)
        rmssd = np.sqrt(np.mean(np.diff(rr_ms) ** 2))
        rr_seconds = rr_ms / 1000
        spread = np.ptp(rr_seconds)
        baevsky = np.nan
        if spread > 0:
            counts, edges = np.histogram(rr_seconds, bins=10)
            peak = np.argmax(counts)
            baevsky = (100 * counts[peak] / len(rr_ms)) / (2 * edges[peak] * spread)
        return np.array([mean_hr, rmssd, baevsky])
