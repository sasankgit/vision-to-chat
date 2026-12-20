"""Download the files required for offline inference."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from http.client import HTTPException
import shutil
import sys
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / ".models"
REVISION = "182b62837773ab01052d4ac21ef1d2203ea7d267"
SOURCE = ROOT / ".model-source" / f"auto_avsr-{REVISION}"
CHECKPOINT = MODELS / "auto-avsr.pth"
CHECKPOINT_SIZE = 1_001_892_616
CHECKPOINT_SHA256 = "fbf7cd70ff1c0e694b3030fb779dbb4570f04e4b841d62f9296c229e94878ddb"
FACE_MODEL = MODELS / "face_landmarker.task"
FACE_MODEL_SIZE = 3_758_596
FACE_MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
FACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
CHECKPOINT_URL = (
    "https://drive.usercontent.google.com/download?"
    "id=1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_&export=download&confirm=t"
)


def matches_file(path, size, checksum):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest() == checksum


def download(url, destination, expected_size=None, byte_range=None, checksum=None):
    request = Request(url)
    if byte_range is not None:
        start, end = byte_range
        request.add_header("Range", f"bytes={start}-{end}")
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        with urlopen(request, timeout=90) as response, temporary.open("wb") as output:
            if response.headers.get_content_type() == "text/html":
                raise RuntimeError("The server returned a web page instead of a model file.")
            if byte_range is not None:
                expected_range = f"bytes {start}-{end}/{CHECKPOINT_SIZE}"
                if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                    raise RuntimeError(f"The server did not send the requested bytes {start}-{end}.")
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if expected_size is not None and temporary.stat().st_size != expected_size:
            raise RuntimeError(f"Incomplete download of {destination.name}.")
        if checksum is not None and not matches_file(temporary, expected_size, checksum):
            raise RuntimeError(f"Checksum mismatch for {destination.name}.")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def download_checkpoint():
    print("Downloading the 1 GB Auto-AVSR checkpoint...", flush=True)
    folder = MODELS / "parts"
    folder.mkdir(exist_ok=True)
    chunk_size = 8 * 1024 * 1024
    starts = range(0, CHECKPOINT_SIZE, chunk_size)

    def get_chunk(start):
        destination = folder / str(start)
        end = min(start + chunk_size, CHECKPOINT_SIZE) - 1
        size = end - start + 1
        if destination.is_file() and destination.stat().st_size == size:
            return destination
        for attempt in range(3):
            try:
                download(f"{CHECKPOINT_URL}&chunk={start}", destination, size, (start, end))
                return destination
            except (HTTPException, OSError, RuntimeError):
                if attempt == 2:
                    raise

    temporary = CHECKPOINT.with_suffix(".assembling")
    try:
        with ThreadPoolExecutor(max_workers=12) as executor, temporary.open("wb") as output:
            for index, part in enumerate(executor.map(get_chunk, starts), 1):
                with part.open("rb") as source:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                if index % 10 == 0:
                    print(f"  {index * 100 // len(starts)}% complete", flush=True)
        valid = matches_file(temporary, CHECKPOINT_SIZE, CHECKPOINT_SHA256)
        for start in starts:
            (folder / str(start)).unlink()
        folder.rmdir()
        if not valid:
            raise RuntimeError("Checkpoint checksum mismatch. Run setup again to retry.")
        temporary.replace(CHECKPOINT)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    MODELS.mkdir(exist_ok=True)
    if not (SOURCE / ".ready").is_file() or not (SOURCE / "lightning.py").is_file():
        archive = MODELS / "auto-avsr-source.zip"
        if not archive.is_file():
            print("Downloading Auto-AVSR source...", flush=True)
            download(f"https://codeload.github.com/mpc001/auto_avsr/zip/{REVISION}", archive)
        try:
            with ZipFile(archive) as files:
                files.extractall(SOURCE.parent)
            (SOURCE / ".ready").touch()
        finally:
            archive.unlink(missing_ok=True)
    if not matches_file(FACE_MODEL, FACE_MODEL_SIZE, FACE_MODEL_SHA256):
        print("Downloading the face tracker...", flush=True)
        download(FACE_URL, FACE_MODEL, FACE_MODEL_SIZE, checksum=FACE_MODEL_SHA256)
    if not matches_file(CHECKPOINT, CHECKPOINT_SIZE, CHECKPOINT_SHA256):
        download_checkpoint()
    print("Model files are ready.")


if __name__ == "__main__":
    try:
        main()
    except (BadZipFile, HTTPException, OSError, RuntimeError, ValueError) as error:
        sys.exit(f"Model setup failed: {error}")
