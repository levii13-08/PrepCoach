"""Restore the pinned public corpus on a fresh Community Cloud filesystem."""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from app.config import VECTORSTORE_DIR


def restore_demo_index() -> None:
    url = os.environ["PREPCOACH_INDEX_URL"]
    digest = os.environ["PREPCOACH_INDEX_SHA256"].lower()
    marker = VECTORSTORE_DIR / ".release-sha256"
    if marker.is_file() and marker.read_text(encoding="ascii") == digest:
        return
    if VECTORSTORE_DIR.exists():
        raise RuntimeError("The configured index destination is already occupied.")
    VECTORSTORE_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=VECTORSTORE_DIR.parent) as directory:
        staging = Path(directory)
        archive = staging / "index.zip"
        checksum = hashlib.sha256()
        with urlopen(url, timeout=30) as response, archive.open("wb") as target:
            while chunk := response.read(1024 * 1024):
                checksum.update(chunk)
                target.write(chunk)
        if checksum.hexdigest() != digest:
            raise RuntimeError("Unexpected index checksum.")
        index = staging / "index"
        index.mkdir()
        with ZipFile(archive) as bundle:
            for member in bundle.infolist():
                target = (index / member.filename).resolve()
                if index.resolve() not in target.parents:
                    raise RuntimeError("Invalid index archive path.")
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(member) as source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)
        if not (index / "chroma.sqlite3").is_file():
            raise RuntimeError("Index archive is missing its database.")
        (index / marker.name).write_text(digest, encoding="ascii")
        index.rename(VECTORSTORE_DIR)
