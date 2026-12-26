"""Working copies of the authors' code, with or without the changes in docker/patches."""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PATCHES = {p.stem.split("_")[0]: p for p in sorted((REPO / "docker/patches").glob("*.patch"))}


def select(text):
    """'' -> none, 'all' -> all, '1,3' -> these numbers."""
    numbers = list(PATCHES) if text == "all" else [n.strip() for n in text.split(",") if n.strip()]
    unknown = [n for n in numbers if n not in PATCHES]
    if unknown:
        raise SystemExit(f"unknown patch {unknown}: use 'all' or numbers of {list(PATCHES)}")
    return sorted(numbers)


def working_copy(folder, numbers):
    """Copy the authors' code into folder and apply the numbered patches."""
    folder.mkdir(parents=True)
    shutil.copy(REPO / "agriSORT.py", folder)
    for name in ("tools", "tracker"):
        shutil.copytree(REPO / name, folder / name, ignore=shutil.ignore_patterns("__pycache__"))
    (folder / "yolov5").symlink_to(REPO / "yolov5")
    for number in numbers:
        subprocess.run(["git", "apply", str(PATCHES[number])], cwd=folder, check=True)
    return folder


if __name__ == "__main__":
    working_copy(Path(sys.argv[1]), select(sys.argv[2]))
