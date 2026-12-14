"""Siapkan PlantVillage versi Mendeley tanpa augmentasi untuk S3."""
import hashlib
from http.client import HTTPException
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


DATASET_DIR = "Plant_leave_diseases_dataset_without_augmentation"
ARCHIVE_NAME = "Plant_leaf_diseases_dataset_without_augmentation.zip"
MENDELEY_URL = (
    "https://data.mendeley.com/public-files/datasets/tywbtsjrjv/files/"
    "d5652a28-c1d8-4b76-97f3-72fb80f94efc/file_downloaded"
)
MENDELEY_SHA256 = "ac3432453984d02a86197987e775a5429d0d59e7cc7c35bcf5a8f50349b90ff0"
MIRROR_REF = "hcharhi/plant-leaf-diseases-mendeley-tywbtsjrjv"
MIRROR_VERSION = 1
MIRROR_URL = f"https://www.kaggle.com/api/v1/datasets/download/{MIRROR_REF}?datasetVersionNumber={MIRROR_VERSION}"
MIRROR_SUBDIR = Path(ARCHIVE_NAME).stem
MIRROR_PATH = f"{MIRROR_SUBDIR}/{DATASET_DIR}"
MIRROR_INDEX_SHA256 = "d4fc842a811b0c59dab90fe2da756429a3193dad000c041cc3d7a05fe551db7b"
KAGGLE_INPUT = Path("/kaggle/input")


def _download(url, target):
    for attempt in range(2):
        request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urlopen(request, timeout=90) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, 1 << 20)
            return
        except (URLError, TimeoutError, ConnectionError, HTTPException) as error:
            transient = not isinstance(error, HTTPError) or error.code in (408, 429, 500, 502, 503, 504)
            if attempt or not transient:
                raise
            print(f"Unduhan terputus ({error}). Mengulang sekali ...", flush=True)
            sleep(2)


def _extract_original(archive, staging):
    with archive.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != MENDELEY_SHA256:
            raise ValueError(f"SHA-256 {archive.name} berbeda dari arsip resmi Mendeley.")
    with ZipFile(archive) as images:
        images.extractall(staging)


def _extract_mirror(archive, staging):
    prefix = f"{MIRROR_PATH}/"
    with ZipFile(archive) as images:
        entries = {member.filename.removeprefix(prefix): member for member in images.infolist()
                   if member.filename.startswith(prefix) and not member.is_dir()}
        index = "".join(f"{path}\t{member.file_size}\t{member.CRC:08x}\n"
                        for path, member in sorted(entries.items()))
        if hashlib.sha256(index.encode("utf-8")).hexdigest() != MIRROR_INDEX_SHA256:
            raise ValueError("Isi salinan Kaggle berbeda dari indeks PlantVillage yang diverifikasi.")
        for member in entries.values():
            images.extract(member, staging)
    (staging / MIRROR_SUBDIR / DATASET_DIR).rename(staging / DATASET_DIR)


def _attach_kaggle_mirror():
    try:
        import kagglehub
    except ImportError:
        return None
    try:
        folder = Path(kagglehub.dataset_download(f"{MIRROR_REF}/versions/{MIRROR_VERSION}", path=MIRROR_PATH))
    except Exception as error:
        print(f"KaggleHub belum dapat memasang PlantVillage ({type(error).__name__}). Mencoba unduhan ZIP ...",
              flush=True)
        return None
    return folder if folder.is_dir() else None


def prepare_plantvillage(cache, data_root=None):
    """Pakai folder input, cache, ZIP asli, atau unduh arsip resmi dan salinan cadangannya."""
    cache = Path(cache)
    dataset = cache / DATASET_DIR
    source = Path(data_root).expanduser() if data_root is not None else None
    if source is not None and not source.exists():
        raise FileNotFoundError(f"DATA_ROOT tidak ditemukan: {source}")
    if source is not None and source.is_dir():
        return next((folder for folder in (source / DATASET_DIR, source / MIRROR_PATH)
                     if folder.is_dir()), source)
    if source is None:
        if dataset.is_dir():
            return dataset
        mounted = next((folder for folder in KAGGLE_INPUT.rglob(DATASET_DIR) if folder.is_dir()), None)
        if mounted is not None:
            return mounted
        source = next((archive for archive in KAGGLE_INPUT.rglob(ARCHIVE_NAME) if archive.is_file()), None)
        if source is None and KAGGLE_INPUT.is_dir():
            mounted = _attach_kaggle_mirror()
            if mounted is not None:
                return mounted

    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as temporary:
        staging = Path(temporary)
        if source is not None:
            _extract_original(source, staging)
        else:
            saved = cache / "noaug.zip"
            original = saved if saved.is_file() else staging / ARCHIVE_NAME
            try:
                if not original.is_file():
                    print("Mengunduh PlantVillage tanpa augmentasi dari Mendeley (868 MB) ...", flush=True)
                    _download(MENDELEY_URL, original)
                _extract_original(original, staging)
            except (URLError, TimeoutError, ConnectionError, HTTPException, ValueError, BadZipFile) as error:
                print(f"Sumber Mendeley gagal ({error}). Mencoba salinan data di Kaggle ...", flush=True)
                mirror = staging / "plantvillage-kaggle.zip"
                try:
                    _download(MIRROR_URL, mirror)
                    _extract_mirror(mirror, staging)
                except (URLError, TimeoutError, ConnectionError, HTTPException, ValueError, BadZipFile) as failure:
                    raise RuntimeError(
                        f"Unduhan PlantVillage gagal ({failure}). Tambahkan input Kaggle "
                        "hcharhi/plant-leaf-diseases-mendeley-tywbtsjrjv atau atur DATA_ROOT ke folder "
                        "tanpa augmentasi atau ZIP asli Mendeley."
                    ) from failure
        try:
            (staging / DATASET_DIR).rename(dataset)
        except OSError:
            if not dataset.is_dir():
                raise
    return dataset
