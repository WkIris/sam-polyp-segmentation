"""Download the two Oxford-IIIT Pet archives and verify TFDS checksums before reading."""
from hashlib import file_digest
from pathlib import Path
from urllib.request import urlopen
import shutil
import time

DEST = Path(__file__).resolve().parents[2]/".sam-work/followup_1212/pets"
SHA = {
    "annotations.tar.gz": "52425fb6de5c424942b7626b428656fcbd798db970a937df61750c0f1d358e91",
    "images.tar.gz": "67195c5e1c01f1ab5f9b6a5d22b8c27a580d896ece458917e61d459337fa318d",
}
SOURCES = ("https://thor.robots.ox.ac.uk/~vgg/data/pets/",
           "https://www.robots.ox.ac.uk/~vgg/data/pets/data/")


def verify(archive, expected):
    with archive.open("rb") as fp:
        if file_digest(fp, "sha256").hexdigest() != expected:
            raise ValueError(f"Not the original dataset archive: {archive.name}")


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA.items():
        dest = root / name
        if dest.exists():
            verify(dest, expected)
            continue
        tmp = dest.with_suffix(".download")
        for source in SOURCES * 2:
            try:
                with urlopen(source + name, timeout=90) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                verify(tmp, expected)
                tmp.replace(dest)
                print(name, expected, flush=True)
                break
            except (OSError, ValueError) as e:
                print(source, name, str(e), flush=True)
                time.sleep(4)
        else:
            raise RuntimeError(f"Did not receive verified archive {name}")


if __name__ == "__main__":
    fetch(DEST)
