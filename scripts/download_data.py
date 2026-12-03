"""Unduh dataset Mendeley (versi TANPA augmentasi) dan cek SHA-256. Pakai: python scripts/download_data.py"""
import hashlib
import urllib.request
import zipfile
from pathlib import Path

URL = "https://data.mendeley.com/public-files/datasets/tywbtsjrjv/files/d5652a28-c1d8-4b76-97f3-72fb80f94efc/file_downloaded"
SHA256 = "ac3432453984d02a86197987e775a5429d0d59e7cc7c35bcf5a8f50349b90ff0"
OUT = Path("data")

OUT.mkdir(exist_ok=True)
zp = OUT / "noaug.zip"
if not zp.exists():
    urllib.request.urlretrieve(URL, zp)
h = hashlib.sha256()
with open(zp, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
assert h.hexdigest() == SHA256, "SHA-256 tidak cocok, unduh ulang"
zipfile.ZipFile(zp).extractall(OUT)
print("OK ->", OUT / "Plant_leave_diseases_dataset_without_augmentation")
