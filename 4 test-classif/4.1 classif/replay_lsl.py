"""Публикация синтетических или записанных эпох ЭЭГ в LSL."""

import argparse
from time import sleep

import numpy as np
from pylsl import StreamInfo, StreamOutlet, local_clock

from eeg_classifier import CHANNELS, SFREQ
from session_data import load_npz, synthetic_session


def replay(epochs, unit, source_id, speed):
    chunk_size = 25
    info = StreamInfo("Study EEG", "EEG", len(CHANNELS), SFREQ, "float32", source_id)
    channels = info.desc().append_child("channels")
    for label in CHANNELS:
        channel = channels.append_child("channel")
        channel.append_child_value("label", label)
        channel.append_child_value("unit", unit)
    outlet = StreamOutlet(info, chunk_size=chunk_size)
    if not outlet.wait_for_consumers(20):
        raise TimeoutError("Приёмник LSL не подключился за 20 секунд")
    start = local_clock()
    data = epochs.reshape(-1, len(CHANNELS)).astype(np.float32)
    for begin in range(0, len(data), chunk_size):
        end = min(begin + chunk_size, len(data))
        elapsed = (end - 1) / SFREQ
        sleep(max(0, start + elapsed / speed - local_clock()))
        outlet.push_chunk(data[begin:end], timestamp=start + elapsed)
    # Даём подписчику забрать последний блок перед уничтожением outlet.
    sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", help="эмулировать контрольные эпохи из этого файла")
    parser.add_argument("--source-id", default="study-eeg")
    parser.add_argument("--epochs", type=int, help="число первых эпох для публикации")
    parser.add_argument("--speed", type=float, default=1, help="1 — реальное время")
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed должен быть конечным и положительным")
    _, _, epochs, _, unit = load_npz(args.npz) if args.npz else synthetic_session()
    if args.epochs is not None and not 1 <= args.epochs <= len(epochs):
        parser.error(f"--epochs должен быть от 1 до {len(epochs)}")
    try:
        replay(epochs[:args.epochs], unit, args.source_id, args.speed)
    except TimeoutError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
