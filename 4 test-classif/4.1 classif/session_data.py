"""Эмуляция и загрузка размеченных эпох для одного участника за раз."""

import numpy as np

from eeg_classifier import CHANNELS, SAMPLES, SFREQ, as_epochs


def synthetic_session():
    """Два фона и четыре размеченные эпохи для проверки тракта."""
    time = np.arange(SAMPLES) / SFREQ
    rng = np.random.default_rng(42)

    def make(alpha, theta, beta):
        wave = lambda hz: np.sin(2 * np.pi * hz * time)
        frontal = theta * wave(6) + beta * wave(19) + 2 * wave(1.25)
        occipital = alpha * wave(10) + 5 * wave(19)
        return np.column_stack((frontal, frontal, occipital, occipital)) + rng.normal(
            0, 1.2, (SAMPLES, 4)
        )

    gz = np.stack([make(18, 8, 11) for _ in range(2)])
    go = np.stack([make(14, 8, 11) for _ in range(2)])
    epochs = np.stack([make(18, 8, 11), make(5, 16, 8),
                       make(18, 8, 11), make(5, 16, 8)])
    return gz, go, epochs, np.array([0, 1, 0, 1]), "uV"


def load_npz(path):
    """Читает калибровку и контрольные эпохи из NPZ, без pickle."""
    with np.load(path, allow_pickle=False) as data:
        if float(data["sfreq"].item()) != SFREQ:
            raise ValueError(f"Частота должна быть {SFREQ} Гц")
        if tuple(data["channels"].tolist()) != CHANNELS:
            raise ValueError(f"Ожидаемый порядок каналов {CHANNELS}")
        unit = str(data["unit"].item())
        gz, go, epochs = (as_epochs(data[key]) for key in ("gz", "go", "eeg"))
        labels = data["y"]
        if labels.shape != (len(epochs),) or not np.all(np.isin(labels, (0, 1))):
            raise ValueError("Нужна одна бинарная метка на каждую контрольную эпоху")
    return gz, go, epochs, labels.astype(int), unit
