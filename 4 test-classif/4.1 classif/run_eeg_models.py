"""Приём ЭЭГ по LSL и классификация неперекрывающихся 30-секундных эпох."""

import argparse
import json
from dataclasses import asdict
from time import monotonic

import numpy as np
from pylsl import StreamInlet, resolve_byprop

from eeg_classifier import BINARY_NAMES, CHANNELS, SAMPLES, SFREQ, EEGClassifier
from session_data import load_npz, synthetic_session


def classify_stream(classifier, source_id, epochs, timeout):
    streams = resolve_byprop("source_id", source_id, minimum=1, timeout=timeout)
    if not streams:
        raise TimeoutError(f"Поток LSL {source_id!r} не найден")
    inlet = StreamInlet(streams[0], recover=False)
    inlet.open_stream(timeout=timeout)
    try:
        info = inlet.info(timeout=timeout)
        if info.channel_count() != len(CHANNELS) or info.nominal_srate() != SFREQ:
            raise ValueError(f"Поток должен передавать четыре канала с частотой {SFREQ} Гц")
        channel = info.desc().child("channels").child("channel")
        labels, units = [], []
        for _ in CHANNELS:
            labels.append(channel.child_value("label"))
            units.append(channel.child_value("unit"))
            channel = channel.next_sibling("channel")
        if tuple(labels) != CHANNELS or units != [classifier.extractor.unit] * len(CHANNELS):
            raise ValueError(f"Ожидаются каналы {CHANNELS} в {classifier.extractor.unit}")
        buffer = np.empty((SAMPLES, len(CHANNELS)))
        size, produced, previous = 0, 0, None
        deadline = monotonic() + timeout
        while epochs is None or produced < epochs:
            data, timestamps = inlet.pull_chunk(timeout=1, max_samples=512)
            if not timestamps:
                if monotonic() >= deadline:
                    raise TimeoutError(f"Поток остановился после {produced} полных эпох")
                continue
            deadline = monotonic() + timeout
            for sample, timestamp in zip(data, timestamps):
                if previous is not None and not 0 < timestamp - previous <= 3 / SFREQ:
                    size = 0
                previous = timestamp
                buffer[size] = sample
                size += 1
                if size == SAMPLES:
                    result = asdict(classifier.predict_epoch(buffer))
                    result["features"] = [value if np.isfinite(value) else None
                                          for value in result["features"]]
                    result["label"] = (None if result["state2"] is None
                                       else BINARY_NAMES[result["state2"]])
                    produced += 1
                    size = 0
                    yield {"epoch": produced, "lsl_t_end": timestamp, **result}
                    if produced == epochs:
                        return
    finally:
        inlet.close_stream()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", help="файл с калибровочными эпохами участника")
    parser.add_argument("--source-id", default="study-eeg")
    parser.add_argument("--epochs", type=int, help="выйти после указанного числа эпох")
    parser.add_argument("--timeout", type=float, default=20)
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs должен быть положительным")
    if args.timeout <= 0:
        parser.error("--timeout должен быть положительным")
    gz, go, _, _, unit = load_npz(args.npz) if args.npz else synthetic_session()
    classifier = EEGClassifier.calibrate(gz, go, unit)
    try:
        for record in classify_stream(classifier, args.source_id, args.epochs, args.timeout):
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)
    except (TimeoutError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
