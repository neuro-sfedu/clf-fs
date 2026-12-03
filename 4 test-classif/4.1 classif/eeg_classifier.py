"""Извлечение признаков, калибровка и пороговая классификация ЭЭГ."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

from condwelch import conditional_welch

CHANNELS = ("F3", "F4", "O1", "O2")
SFREQ = 250
EPOCH_SECONDS = 30
SAMPLES = SFREQ * EPOCH_SECONDS
FEATURE_NAMES = ("av_Oa", "av_Ft", "av_SEM", "av_Fd", "tbr", "av_Fa")
BINARY_MAP = (0, 0, 1, 1)
BINARY_NAMES = ("Активность", "Дремота")
FILTER = np.vstack([
    butter(5, (49, 51), "bandstop", fs=SFREQ, output="sos"),
    butter(5, (0.5, 48.5), "bandpass", fs=SFREQ, output="sos"),
])


def as_epochs(data):
    epochs = np.asarray(data, dtype=float)
    if epochs.ndim != 3 or epochs.shape[1:] != (SAMPLES, len(CHANNELS)) or not len(epochs):
        raise ValueError(f"Ожидается непустой массив (n, {SAMPLES}, 4) в порядке {CHANNELS}")
    return epochs


def filter_epoch(epoch_uv):
    filtered = np.full_like(epoch_uv, np.nan)
    for channel, signal in enumerate(epoch_uv.T):
        valid = np.isfinite(signal)
        boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False]))
        for begin, end in boundaries.reshape(-1, 2):
            filtered[begin:end, channel] = sosfilt(FILTER, signal[begin:end])
    return filtered


class EEGFeatureExtractor:
    """fit/transform для эпох ЭЭГ (эпоха, время, канал)."""

    def __init__(self, unit="uV"):
        if unit not in ("uV", "V"):
            raise ValueError("Единица ЭЭГ должна быть uV или V")
        self.unit = unit

    def fit(self, X, y=None):
        as_epochs(X)
        return self

    def get_feature_names_out(self):
        return np.asarray(FEATURE_NAMES)

    def transform(self, X):
        return np.asarray([self.extract_epoch(epoch)[0] for epoch in as_epochs(X)])

    def extract_epoch(self, epoch):
        epoch = np.asarray(epoch, dtype=float)
        if epoch.shape != (SAMPLES, len(CHANNELS)):
            raise ValueError(f"Эпоха должна иметь форму ({SAMPLES}, 4)")
        eeg_uv = epoch * 1e6 if self.unit == "V" else epoch
        freq, spectra, counts = conditional_welch(filter_epoch(eeg_uv), SFREQ)

        def power(channels, low, high):
            band = (freq >= low) & (freq <= high)
            return spectra[channels, :][:, band].sum(axis=1).mean()

        front, back = slice(0, 2), slice(2, 4)
        oa = power(back, 8, 13)
        ft = power(front, 4, 8)
        sem = power(front, 0.5, 2)
        fd = power(front, 1, 4)
        beta = power(front, 13, 30)
        tbr = ft / beta if beta > 0 else np.nan
        fa = power(front, 8, 13)
        return np.asarray([oa, ft, sem, fd, tbr, fa]), counts


def get_state(oa, sem, ft, tbr, fd):
    """Активная ветка исходника. ft и fd входят в интерфейс эпохи."""
    active = int(oa >= -30) + int(tbr <= 1.5)
    sleep = int(oa <= -60) + int(tbr >= 2.5)
    if active and not sleep:
        return 0
    if sleep and not active:
        return 3
    if active and sleep and sem >= 150:
        return 2
    return 1


@dataclass(frozen=True)
class EEGResult:
    features: tuple
    clean_windows: tuple
    normalized: tuple | None
    state4: int | None
    state2: int | None


class EEGClassifier:
    """Принимает четыре положительных референса в порядке признаков."""

    def __init__(self, references, unit="uV"):
        references = np.asarray(references, dtype=float)
        if references.shape != (4,) or not np.all(np.isfinite(references) & (references > 0)):
            raise ValueError("Нужны четыре конечных положительных референса ЭЭГ")
        self.references = references.copy()
        self.extractor = EEGFeatureExtractor(unit)

    @classmethod
    def calibrate(cls, gz, go, unit="uV"):
        extractor = EEGFeatureExtractor(unit)
        gz_features = extractor.transform(gz)[:, :3]
        go_features = extractor.transform(go)[:, 3:4]

        def mean_valid(features, eye_state):
            valid = np.all(np.isfinite(features) & (features > 0), axis=1)
            if not np.any(valid):
                raise ValueError(f"В калибровке {eye_state} нет пригодных 30-секундных эпох")
            return features[valid].mean(axis=0)

        return cls(np.r_[mean_valid(gz_features, "ГЗ"), mean_valid(go_features, "ГО")], unit)

    def predict_epoch(self, epoch):
        feats, counts = self.extractor.extract_epoch(epoch)
        features, windows = tuple(map(float, feats)), tuple(map(int, counts))
        if not np.all(np.isfinite(feats) & (feats > 0)):
            return EEGResult(features, windows, None, None, None)
        oa, ft, sem, fd = (feats[:4] - self.references) / self.references * 100
        state4 = get_state(oa, sem, ft, feats[4], fd)
        return EEGResult(features, windows, (oa, ft, sem, fd), state4, BINARY_MAP[state4])
