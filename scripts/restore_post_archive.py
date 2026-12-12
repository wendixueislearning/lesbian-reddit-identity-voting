"""Restore the original Parquet byte-for-byte from the repository parts."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

root = Path(__file__).resolve().parents[1] / "data" / "private"
parts = root / "posts_2020_clean_available.parquet.parts"
manifest = json.loads((parts / "manifest.json").read_text())
output = root / manifest["output"]
if output.exists():
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != manifest["sha256"]:
        raise SystemExit(f"Existing file differs from the archive: {output}")
    print(f"Already verified: {output}")
    raise SystemExit(0)

digest = hashlib.sha256()
size = 0
with NamedTemporaryFile(dir=root, delete=False) as temporary:
    staged = Path(temporary.name)
try:
    with staged.open("wb") as target:
        for name in manifest["parts"]:
            with (parts / name).open("rb") as source:
                while block := source.read(1024 * 1024):
                    target.write(block)
                    digest.update(block)
                    size += len(block)
    if size != manifest["size"] or digest.hexdigest() != manifest["sha256"]:
        raise ValueError("The reconstructed Parquet does not match its manifest.")
    os.replace(staged, output)
    print(f"Restored and verified: {output}")
finally:
    staged.unlink(missing_ok=True)
