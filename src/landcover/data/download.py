"""Download and unpack the NPS DataStore files for each park."""

from __future__ import annotations

import shutil
import subprocess
import urllib.request
from pathlib import Path

IRMA_DOWNLOAD = "https://irma.nps.gov/DataStore/DownloadFile/{file_id}"
CHUNK = 8 * 1024 * 1024


def download_file(file_id: int, dest: Path, expected_size: int | None = None) -> Path:
    """Stream a DataStore file to dest, skipping it when a complete copy is already there.

    The DataStore ignores HTTP range requests, so an interrupted download restarts from zero.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        print(f"  have {dest.name}")
        return dest
    url = IRMA_DOWNLOAD.format(file_id=file_id)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {dest.name} from {url}")
    with urllib.request.urlopen(url) as resp, open(part, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done, last_pct = 0, -1
        while chunk := resp.read(CHUNK):
            out.write(chunk)
            done += len(chunk)
            pct = int(100 * done / total) if total else -1
            if pct != last_pct and pct % 5 == 0:
                print(f"    {pct}% ({done / 1e9:.2f} GB)", flush=True)
                last_pct = pct
    if expected_size is not None and part.stat().st_size != expected_size:
        raise OSError(f"{dest.name}: got {part.stat().st_size} bytes, expected {expected_size}")
    part.rename(dest)
    return dest


def extract_zip(archive: Path, out_dir: Path) -> None:
    """Unpack a zip with 7z or unzip.

    The orthomosaic zips use Deflate64 compression, which Python's zipfile cannot read.
    Overview pyramids (*.ovr) are skipped: the pipeline never reads them, they take gigabytes,
    and the Mount Rainier mosaic's .ovr fails to decompress.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("7z"):
        cmd = ["7z", "x", "-y", "-x!*.ovr", f"-o{out_dir}", str(archive)]
    elif shutil.which("unzip"):
        cmd = ["unzip", "-o", "-q", str(archive), "-d", str(out_dir), "-x", "*.ovr"]
    else:
        raise RuntimeError("Install 7z (p7zip-full) or unzip to extract the DataStore archives")
    print(f"  extracting {archive.name}")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def fetch_park(park: str, spec: dict, raw_dir: Path, imagery: bool = True) -> Path:
    """Download and extract one park's vegetation map and, optionally, its orthomosaic."""
    park_dir = raw_dir / park
    items = ["vegmap"] + (["imagery"] if imagery else [])
    for item in items:
        src = spec[item]
        archive = download_file(src["file_id"], park_dir / src["filename"], src.get("size"))
        marker = park_dir / f".{item}_extracted"
        if not marker.exists():
            extract_zip(archive, park_dir / item)
            marker.touch()
    return park_dir


def find_one(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.rglob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {pattern} under {directory}, found {matches}")
    return matches[0]
