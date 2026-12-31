"""File digests for traces and exported audit tables."""
import hashlib
from pathlib import Path


def hash_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
