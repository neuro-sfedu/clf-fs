"""Проверка переноса исходного порогового классификатора из задачи 4.1."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import mne
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "4 test-classif" / "4.1 classif"))
from eeg_classifier import (BINARY_MAP, CHANNELS, EPOCH_SECONDS, FEATURE_NAMES,
                            SFREQ, EEGFeatureExtractor, get_state)

COLORS = {"Б": "#88c4aa", "Д": "#f0bf75", "С": "#a294cf"}
LABELS = {"Б": 0, "Д": 1, "С": 1}


def load(folder, output):
    csv = pd.read_csv(folder / "labels_video.csv", encoding="utf-8-sig")
    csv["description"] = csv.description.str.strip().str.upper()
    assert set(csv.description) <= LABELS.keys() and (csv.duration > 0).all()
    stops = csv.onset + csv.duration
    epochs = []
    with mne.io.read_raw_fif(next(folder.glob("*.fif*")), verbose="ERROR") as raw:
        assert raw.info["sfreq"] == SFREQ
        signal = raw.get_data(picks=list(CHANNELS), reject_by_annotation="NaN").T
        marks = [(a["onset"] - raw.first_time, a["description"].strip().upper())
                 for a in raw.annotations if a["description"].strip().upper() in {"GZ", "GO"}]
        marks.sort()
        extractor = EEGFeatureExtractor(unit="V")

        def features(start):
            i = round(start * SFREQ)
            return extractor.extract_epoch(signal[i:i + EPOCH_SECONDS * SFREQ])[0]

        initial = []
        for start, label in marks:
            if not 0 <= start <= len(signal)/SFREQ-EPOCH_SECONDS:
                continue
            if (not initial and start >= 600) or (initial and start-initial[-1][0] > 31):
                break
            initial.append((start, label, features(start)))

        for start in range(0, len(signal)//SFREQ-EPOCH_SECONDS+1, EPOCH_SECONDS):
            end = start + EPOCH_SECONDS
            if (initial and start < initial[-1][0]+EPOCH_SECONDS) or any(
                start < pos+EPOCH_SECONDS and pos < end for pos, _ in marks
            ):
                continue
            overlap = csv[(csv.onset < end) & (stops > start)]
            covered = overlap[(overlap.onset <= start) & (overlap.onset+overlap.duration >= end)]
            label = covered.iloc[0].description if len(covered) and overlap.description.nunique() == 1 else ""
            epochs.append([start, label, *features(start)])

    frames = pd.DataFrame(epochs, columns=["seconds", "state", *FEATURE_NAMES])
    frames.insert(0, "session", folder.name)
    frames.insert(0, "subject", folder.name.split("_")[0])
    fig, axes = plt.subplots(len(FEATURE_NAMES), 1, figsize=(11, 12), sharex=True, layout="constrained")
    total = len(signal)/SFREQ
    for ax, name in zip(axes, FEATURE_NAMES):
        for row in csv.itertuples():
            if row.onset < total:
                ax.axvspan(row.onset/60, min(row.onset+row.duration,total)/60,
                           color=COLORS[row.description], alpha=.32, lw=0)
        ax.plot(frames.seconds/60, frames[name].where(frames[name]>0), lw=.8, color="#193953")
        ax.set_ylabel(name)
        ax.set_yscale("log")
    axes[-1].set(xlabel="Минуты от начала записи", xlim=(0,total/60))
    axes[0].legend(handles=[Patch(color=c, alpha=.4, label=s) for s,c in COLORS.items()], ncol=3)
    fig.suptitle(folder.name)
    fig.savefig(output / f"{folder.name}.png", dpi=105)
    plt.close(fig)
    bg = {"GZ": [], "GO": []}
    for _, label, values in initial:
        subset = values[:3] if label == "GZ" else values[3:4]
        if np.all(np.isfinite(subset) & (subset > 0)):
            bg[label].append(subset)
    reference = np.r_[np.mean(bg["GZ"],axis=0), np.mean(bg["GO"],axis=0)] if all(bg.values()) else None
    print(folder.name, len(frames), frames.state.value_counts().to_dict(), {k:len(v) for k,v in bg.items()}, flush=True)
    return frames, reference, {k:len(v) for k,v in bg.items()}


def evaluate(source, target, refs, protocol, rows):
    source_features = pd.concat(source)
    cols = list(FEATURE_NAMES[:4])
    awake = source_features.loc[source_features.state=="Б", cols].to_numpy()
    awake = awake[(np.isfinite(awake) & (awake > 0)).all(axis=1)]
    backgrounds = [refs[session] for session in source_features.session.unique() if refs[session] is not None]
    fixed = np.mean(awake,axis=0) if len(awake) else None
    calibrated = np.mean(backgrounds,axis=0) if backgrounds else None
    test = pd.concat(target)
    test = test[test.state.isin(LABELS)]
    values = test[list(FEATURE_NAMES)].to_numpy()
    valid = (np.isfinite(values) & (values>0)).all(axis=1)
    actual = test.state.map(LABELS).to_numpy()[valid]
    row = dict(protocol=protocol, source="+".join(source_features.session.unique()),
               target="+".join(test.session.unique()), labeled=len(test), decisions=len(actual),
               source_waking_windows=len(awake), source_calibrated_sessions=len(backgrounds))
    for mode, ref in [("without_GZ_GO",fixed),("with_GZ_GO",calibrated)]:
        row[mode] = np.nan
        if ref is not None and len(actual):
            relative = 100*(values[valid,:4]-ref)/ref
            pred = [BINARY_MAP[get_state(oa,sem,ft,tbr,fd)]
                    for (oa,ft,sem,fd),tbr in zip(relative,values[valid,4])]
            correct = np.asarray(pred)==actual
            row[mode] = correct.mean()
            row[f"{mode}_balanced"] = np.mean([correct[actual==c].mean() for c in (0,1)]) if len(set(actual))==2 else np.nan
    rows.append(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    args = parser.parse_args()
    output = HERE/"results"
    output.mkdir(exist_ok=True)
    loaded = {f.name:load(f,output) for f in sorted(args.data.iterdir()) if f.is_dir()}
    assert len(loaded)==9
    refs = {name:result[1] for name,result in loaded.items()}
    pd.DataFrame({name:result[2] for name,result in loaded.items()}).T.to_csv(output/"background_counts.csv",index_label="session")
    data = pd.concat([r[0] for r in loaded.values()],ignore_index=True)
    data.to_csv(output/"features.csv",index=False)
    people = {s:[f for _,f in group.groupby("session")] for s,group in data.groupby("subject")}
    rows = []
    for who,sessions in people.items():
        assert len(sessions)==3
        for target in sessions[1:]:
            evaluate(sessions[:1],[target],refs,"within",rows)
        for other, targets in people.items():
            if other!=who:
                evaluate(sessions,targets,refs,"between",rows)
    scores = pd.DataFrame(rows)
    scores.to_csv(output/"accuracy.csv",index=False)
    print(scores.to_string(index=False),flush=True)


if __name__ == "__main__":
    main()
