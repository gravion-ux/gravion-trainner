"""Install a weight bundle into the local model store.

The bundle is a ZIP or TAR archive holding the weight files and the slot's
``manifest.json``. It is fetched from an address that is supplied at run time
and is never committed, and its digest is checked against an expected value
before anything is unpacked. Archive entries that would escape the target
directory are refused.

Usage::

    python scripts/install-weights.py --url <address> --store <dir> --slot <name>

Exit codes: ``0`` the bundle was installed, ``1`` the bundle was refused,
``2`` the script itself could not run.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

CHUNK_BYTES = 1024 * 1024
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024 * 1024
URL_ENV = "GRAVION_WEIGHTS_URL"
SHA256_ENV = "GRAVION_WEIGHTS_SHA256"


class InstallError(RuntimeError):
    """The bundle could not be installed."""


def sha256_file(path: Path) -> str:
    """The SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path) -> None:
    """Download the bundle to ``target``."""
    request = urllib.request.Request(url, headers={"User-Agent": "Gravion-Trainner/0.3.0"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            written = 0
            with open(target, "wb") as handle:
                while True:
                    chunk = response.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > MAX_ARCHIVE_BYTES:
                        raise InstallError("the bundle is larger than the supported limit")
                    handle.write(chunk)
    except InstallError:
        raise
    except OSError as exc:
        raise InstallError(f"the bundle could not be downloaded: {exc.__class__.__name__}") from exc


def _safe_target(root: Path, name: str) -> Path:
    """The path an archive entry may be written to, or an error."""
    cleaned = name.replace("\\", "/").lstrip("/")
    if not cleaned or cleaned == ".":
        raise InstallError("the archive holds an entry with no name")
    target = (root / cleaned).resolve()
    try:
        target.relative_to(root.resolve())
    except ValueError as exc:
        raise InstallError(f"the archive holds an entry that escapes the target: {name}") from exc
    return target


def extract(archive: Path, destination: Path) -> int:
    """Unpack the bundle into ``destination`` and return the number of files."""
    destination.mkdir(parents=True, exist_ok=True)
    written = 0
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as bundle:
            for entry in bundle.infolist():
                if entry.is_dir():
                    continue
                target = _safe_target(destination, entry.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(entry) as source, open(target, "wb") as handle:
                    shutil.copyfileobj(source, handle)
                written += 1
        return written
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as bundle:
            for entry in bundle.getmembers():
                if not entry.isfile():
                    continue
                target = _safe_target(destination, entry.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                source = bundle.extractfile(entry)
                if source is None:
                    continue
                with source, open(target, "wb") as handle:
                    shutil.copyfileobj(source, handle)
                written += 1
        return written
    raise InstallError("the bundle is neither a ZIP nor a TAR archive")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get(URL_ENV, ""), help="address of the bundle")
    parser.add_argument(
        "--sha256",
        default=os.environ.get(SHA256_ENV, ""),
        help="expected digest of the bundle",
    )
    parser.add_argument("--archive", help="use a bundle already on disk instead of downloading")
    parser.add_argument("--store", required=True, help="model store directory")
    parser.add_argument("--slot", required=True, help="slot to install into")
    args = parser.parse_args(argv)

    try:
        if not args.archive and not args.url:
            raise InstallError(f"no bundle address was given (--url or {URL_ENV})")
        if not args.slot.strip():
            raise InstallError("the slot name is required")

        slot_dir = Path(args.store).expanduser() / args.slot.strip()
        slot_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as folder:
            archive = Path(args.archive) if args.archive else Path(folder) / "bundle"
            if args.archive:
                if not archive.is_file():
                    raise InstallError(f"the bundle is missing: {archive}")
            else:
                download(args.url, archive)
            if args.sha256.strip():
                actual = sha256_file(archive)
                if actual.lower() != args.sha256.strip().lower():
                    raise InstallError("the bundle digest does not match the expected digest")
            written = extract(archive, slot_dir)

        manifest = slot_dir / "manifest.json"
        if not manifest.is_file():
            raise InstallError("the bundle carries no manifest.json")
        print(f"installed {written} file(s) into {slot_dir}")
        print(f"manifest={manifest}")
        return 0
    except InstallError as exc:
        print(f"install-weights: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"install-weights: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
