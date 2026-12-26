#!/usr/bin/env python3
"""Fetch the public AgriSORT weights and dataset from the authors' Google Drive.

Usage: python3 docker/fetch_data.py <data> [sequence ...]

Creates <data>/best.pt and <data>/Dataset/<sequence>/{Images,gt}. No login is
needed. Files already complete are skipped, so the script can be restarted.
The full data set has 800 PNG images (about 2 GB).
"""
import re
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WEIGHTS = "1Kl3srt2J0u48Gyx6M1YvrqMnCTNrQz-W"
DATASET = "1sbsUwCtGQtA58cLVP5sd37tjjkMFCh05"
FOLDER_URL = "https://drive.google.com/embeddedfolderview?id={}#list"
FILE_URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
ENTRY = re.compile(
    r'(folders|file/d)/([A-Za-z0-9_-]+)[^"]*".*?flip-entry-title">([^<]+)<', re.S
)
EXPECTED = {"CloseUp1": 300, "CloseUp2": 300, "Overview1": 100, "Overview2": 100}


def listing(folder_id):
    """Return [(is_folder, id, name)] of a public Drive folder."""
    with urllib.request.urlopen(FOLDER_URL.format(folder_id), timeout=60) as reply:  # nosec B310
        page = reply.read().decode("utf-8")
    return [(kind == "folders", fid, name) for kind, fid, name in ENTRY.findall(page)]


def fetch(job):
    """Download one file, checking its length."""
    file_id, target = job
    if target.exists():
        return
    part = target.with_name(target.name + ".part")
    for attempt in range(6):
        try:
            with urllib.request.urlopen(FILE_URL.format(file_id), timeout=120) as reply:  # nosec B310
                if "text/html" in reply.headers.get("Content-Type", ""):
                    raise OSError("Drive returned a web page instead of the file")
                size = int(reply.headers["Content-Length"])
                with open(part, "wb") as out:
                    shutil.copyfileobj(reply, out)
            if part.stat().st_size != size:
                raise OSError("incomplete download")
            part.rename(target)
            return
        except OSError as error:
            print(f"{target.name}: {error}, retry {attempt + 1}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"could not download {target}")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1])
    wanted = sys.argv[2:] or list(EXPECTED)
    root.mkdir(parents=True, exist_ok=True)
    jobs = [(fid, root / name) for _, fid, name in listing(WEIGHTS) if name == "best.pt"]
    for _, sequence_id, sequence in listing(DATASET):
        if sequence not in wanted:
            continue
        for _, folder_id, folder in listing(sequence_id):
            if folder not in ("Images", "gt"):
                continue
            target = root / "Dataset" / sequence / folder
            target.mkdir(parents=True, exist_ok=True)
            files = listing(folder_id)
            if folder == "Images" and len(files) != EXPECTED[sequence]:
                raise SystemExit(f"{sequence}: {len(files)} images listed")
            for _, fid, name in files:
                if not re.fullmatch(r"[\w.-]+", name):
                    raise SystemExit(f"unexpected file name {name!r}")
                jobs.append((fid, target / name))
    print(f"{len(jobs)} files", flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, jobs))
    print("done")


if __name__ == "__main__":
    main()
