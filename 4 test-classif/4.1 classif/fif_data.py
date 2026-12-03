"""Адаптер пар FIF/CSV из папки преподавателя."""

import argparse
import csv
from pathlib import Path

import numpy as np

from eeg_classifier import CHANNELS, EPOCH_SECONDS, SAMPLES, SFREQ

LABELS = {"Б": 0, "Д": 1}


def load_fif(fif_path, csv_path):
    import mne

    raw = mne.io.read_raw_fif(fif_path, preload=False, verbose="ERROR")
    if raw.info["sfreq"] != SFREQ:
        raise ValueError(f"{fif_path}: требуется ЭЭГ на {SFREQ} Гц")
    missing = set(CHANNELS) - set(raw.ch_names)
    if missing:
        raise ValueError(f"{fif_path}: отсутствуют каналы {sorted(missing)}")
    if raw.get_channel_types(picks=list(CHANNELS)) != ["eeg"] * len(CHANNELS):
        raise ValueError(f"{fif_path}: четыре указанных канала должны иметь тип eeg")

    with Path(csv_path).open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    blocks = []
    for row in rows:
        onset, duration = float(row["onset"]), float(row["duration"])
        label = LABELS[row["description"].strip().upper()]
        if not np.isfinite(onset + duration) or onset < 0 or duration <= 0:
            raise ValueError(f"{csv_path}: некорректный интервал {row}")
        blocks.append((raw.time_as_index(onset, use_rounding=True)[0],
                       raw.time_as_index(onset + duration, use_rounding=True)[0], label))
    blocks.sort()
    if not blocks or any(a[1] > b[0] for a, b in zip(blocks, blocks[1:])):
        raise ValueError(f"{csv_path}: нужны непересекающиеся размеченные интервалы")

    def get_epoch(start):
        return raw.get_data(
            picks=list(CHANNELS), start=start, stop=start + SAMPLES,
            reject_by_annotation="NaN",
        ).T

    markers = sorted(
        (raw.time_as_index(mark["onset"] - raw.first_time, use_rounding=True)[0],
         mark["description"].strip().upper())
        for mark in raw.annotations
        if mark["description"].strip().upper() in ("GZ", "GO")
    )
    baseline = {"GZ": [], "GO": []}
    calibration_end = 0
    if markers and 0 <= markers[0][0] < blocks[0][0]:
        previous_start = markers[0][0]
        for start, label in markers:
            end = start + SAMPLES
            if start - previous_start > (EPOCH_SECONDS + 1) * SFREQ or end > raw.n_times:
                break
            baseline[label].append(get_epoch(start))
            calibration_end = end
            previous_start = start
    if not all(baseline.values()):
        raise ValueError(f"{Path(fif_path).name}: нет начальной серии фоновых проб GZ/GO")

    epochs, labels = [], []
    for start, end, label in blocks:
        stop = min(end, raw.n_times)
        for index in range(start, stop - SAMPLES + 1, SAMPLES):
            if index < calibration_end or any(
                index < onset + SAMPLES and onset < index + SAMPLES for onset, _ in markers
            ):
                continue
            epochs.append(get_epoch(index))
            labels.append(label)
    if not epochs:
        raise ValueError(f"{fif_path}: нет полных контрольных эпох")
    return (np.stack(baseline["GZ"]), np.stack(baseline["GO"]),
            np.stack(epochs), np.array(labels), "V")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fif")
    parser.add_argument("csv")
    parser.add_argument("output")
    args = parser.parse_args()
    gz, go, eeg, y, unit = load_fif(args.fif, args.csv)
    np.savez_compressed(args.output, gz=gz, go=go, eeg=eeg, y=y, unit=unit,
                        sfreq=SFREQ, channels=CHANNELS)


if __name__ == "__main__":
    main()
