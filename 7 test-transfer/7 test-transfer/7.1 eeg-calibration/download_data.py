"""Загрузка FIF и видеоразметки из общей папки задачи."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from urllib.parse import urlencode
from urllib.request import urlopen
import json

API = "https://cloud-api.yandex.net/v1/disk/public/resources"
PUBLIC = "https://disk.360.yandex.ru/d/wJsD7RGkJ4CwmA"
PEOPLE = {"20240508": "A", "20240702": "B", "20240520": "C"}


def listing(path):
    query = urlencode({"public_key": PUBLIC, "path": path, "limit": 100})
    with urlopen(f"{API}?{query}", timeout=40) as response:
        return json.load(response)["_embedded"]["items"]


def download(folder, dest):
    stamp = folder["name"].rsplit("_", 1)[-1]
    session = dest / f"{PEOPLE[stamp[:8]]}_{stamp}"
    session.mkdir(parents=True, exist_ok=True)
    for entry in listing(folder["path"]):
        name = entry["name"]
        if name.endswith(".fif.gz"):
            name = "record_raw.fif.gz"
        elif name != "labels_video.csv":
            continue
        target = session / name
        if target.is_file() and target.stat().st_size == entry["size"]:
            continue
        temp = target.with_suffix(".part")
        with urlopen(entry["file"], timeout=120) as source, temp.open("wb") as target_file:
            shutil.copyfileobj(source, target_file)
        if temp.stat().st_size != entry["size"]:
            raise IOError(f"Неполная загрузка: {target}")
        temp.replace(target)
    for name in ("record_raw.fif.gz", "labels_video.csv"):
        if not (session / name).is_file():
            raise FileNotFoundError(session / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    destination = parser.parse_args().destination
    sessions = [folder for folder in listing("/ЭЭГ данные")
                if folder["type"] == "dir" and folder["name"].rsplit("_", 1)[-1][:8] in PEOPLE]
    if len(sessions) != 9:
        raise ValueError(f"Ожидалось девять сессий, получено {len(sessions)}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda folder: download(folder, destination), sessions))
