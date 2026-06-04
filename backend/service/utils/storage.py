import os
from pathlib import Path
from uuid import uuid4

from service.config import settings


def ensure_directory(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_upload(file_bytes: bytes, original_name: str) -> str:
    ensure_directory(settings.uploads_dir)
    extension = Path(original_name).suffix or ".jpg"
    filename = f"{uuid4().hex}{extension}"
    path = Path(settings.uploads_dir) / filename
    path.write_bytes(file_bytes)
    return str(path)


def build_output_path(filename: str) -> str:
    ensure_directory(settings.output_dir)
    return str(Path(settings.output_dir) / filename)
