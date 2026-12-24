"""Построение проекции признаков по сохранённому CSV задачи 7.1."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

results = Path(__file__).resolve().parent / "results"
df = pd.read_csv(results / "features.csv")
columns = df.columns[4:]
good = np.isfinite(df[columns]).all(axis=1) & (df[columns] > 0).all(axis=1)
df = df[good].copy()
coords = TSNE(random_state=42, init="pca", perplexity=30).fit_transform(
    StandardScaler().fit_transform(np.log(df[columns]))
)
df[["x", "y"]] = coords
fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
for ax, field, title in zip(axes, ("subject", "session"), ("Испытуемые", "Сессии")):
    for label, group in df.groupby(field):
        ax.scatter(group.x, group.y, s=8, alpha=.55, label=label)
    ax.set(title=title, xlabel="t-SNE 1", ylabel="t-SNE 2")
    ax.legend(fontsize=7)
fig.savefig(results / "tsne.png", dpi=125)
