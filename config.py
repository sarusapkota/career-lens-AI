import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True, parents=True)

MAX_CONTENT_LENGTH = 16 * 1024 * 1024

INSTANCE_DIR = BASE_DIR / "instance"
INSTANCE_DIR.mkdir(exist_ok=True, parents=True)

DATABASE_PATH = INSTANCE_DIR / "database.db"
SQLITE_URI = f"sqlite:///{DATABASE_PATH.as_posix()}"

DEBUG = True
