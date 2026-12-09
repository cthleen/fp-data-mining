"""Unduh dataset Mendeley (versi TANPA augmentasi) dan cek SHA-256. Pakai: python scripts/download_data.py"""
import hashlib
import argparse
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://data.mendeley.com/public-files/datasets/tywbtsjrjv/files/d5652a28-c1d8-4b76-97f3-72fb80f94efc/file_downloaded"
SHA256 = "ac3432453984d02a86197987e775a5429d0d59e7cc7c35bcf5a8f50349b90ff0"
ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=ROOT / "data", help="folder output dataset (default: <repo>/data)")
OUT = parser.parse_args().output.expanduser().resolve()
DATASET = "Plant_leave_diseases_dataset_without_augmentation"

OUT.mkdir(parents=True, exist_ok=True)
zp = OUT / "noaug.zip"
if zp.exists():
    h = hashlib.sha256()
    with open(zp, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != SHA256:
        zp.unlink()
if not zp.exists():
    tmp = zp.with_suffix(".zip.part")
    last_error = None
    for attempt in range(1, 6):
        try:
            req = urllib.request.Request(URL, headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "application/zip,application/octet-stream,*/*",
            })
            with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.replace(zp)
            last_error = None
            break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            tmp.unlink(missing_ok=True)
            if attempt < 5:
                print(f"Unduhan gagal (percobaan {attempt}/5): {exc}; mencoba lagi...")
                time.sleep(min(2 ** attempt, 20))
    if last_error is not None:
        raise RuntimeError(
            f"Gagal mengunduh dataset dari Mendeley setelah 5 percobaan. "
            f"Periksa koneksi internet atau jalankan ulang nanti. Detail terakhir: {last_error}"
        ) from last_error
h = hashlib.sha256()
with open(zp, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
if h.hexdigest() != SHA256:
    zp.unlink(missing_ok=True)
    raise RuntimeError("SHA-256 dataset tidak cocok; arsip dihapus. Jalankan ulang unduhan.")
with zipfile.ZipFile(zp) as archive:
    members = [m for m in archive.infolist() if m.filename.split("/")[-1]]
    unsafe = [m.filename for m in members if Path(m.filename).is_absolute() or ".." in Path(m.filename).parts]
    if unsafe:
        raise RuntimeError(f"Arsip mengandung path tidak aman: {unsafe[0]}")
    archive.extractall(OUT, members=members)
dataset = OUT / DATASET
if not dataset.is_dir():
    raise FileNotFoundError(f"Folder dataset tidak ditemukan setelah ekstraksi: {dataset}")
print("OK ->", dataset)
