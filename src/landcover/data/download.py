"""Download and unpack the NPS DataStore files for each park."""

from __future__ import annotations

import http.client
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

IRMA_DOWNLOAD = "https://irma.nps.gov/DataStore/DownloadFile/{file_id}"
CHUNK = 8 * 1024 * 1024
TIMEOUT_S = 120  # give up on a stalled connection after this long, then resume


def download_file(file_id: int, dest: Path, expected_size: int | None = None,
                  url: str | None = None, max_retries: int = 20) -> Path:
    """Stream a DataStore file to dest, skipping it when a complete copy is already there.

    Data goes to dest + ".part" first. If the connection drops, the download resumes from the
    end of the .part file with an HTTP range request, also across separate runs of the script.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        print(f"  have {dest.name}")
        return dest
    url = url or IRMA_DOWNLOAD.format(file_id=file_id)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {dest.name} from {url}")
    failures = 0
    while True:
        offset = part.stat().st_size if part.exists() else 0
        if expected_size is not None and offset == expected_size:
            break
        if expected_size is not None and offset > expected_size:
            part.unlink()  # longer than the real file: start over
            continue
        try:
            offset = _fetch_from(url, part, offset, expected_size)
        except (OSError, http.client.HTTPException) as err:  # includes URLError, timeouts, resets
            failures += 1
            if failures > max_retries:
                raise
            wait = min(60, 2**failures)
            print(f"    connection lost at {_size(part) / 1e9:.2f} GB ({err}); "
                  f"retrying in {wait} s", flush=True)
            time.sleep(wait)
            continue
        if expected_size is None:
            break
        if offset < expected_size:  # server closed the stream early without an error
            failures += 1
            if failures > max_retries:
                raise OSError(f"{dest.name}: stuck at {offset} of {expected_size} bytes")
            print(f"    stream ended at {offset / 1e9:.2f} GB; resuming", flush=True)
    if expected_size is not None and part.stat().st_size != expected_size:
        raise OSError(f"{dest.name}: got {part.stat().st_size} bytes, expected {expected_size}")
    part.rename(dest)
    return dest


def _size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def _fetch_from(url: str, part: Path, offset: int, expected_size: int | None) -> int:
    """Append bytes from offset onward to part. Returns the new size of part."""
    request = urllib.request.Request(url)
    if offset:
        request.add_header("Range", f"bytes={offset}-")
        print(f"    resuming from {offset / 1e9:.2f} GB", flush=True)
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as resp:
        content_range = resp.headers.get("Content-Range", "")
        if offset and not (resp.status == 206 and content_range.startswith(f"bytes {offset}-")):
            print("    server did not resume; starting over", flush=True)
            offset = 0
        total = expected_size or offset + int(resp.headers.get("Content-Length") or 0)
        done, last_pct = offset, int(100 * offset / total) if total else -1
        with open(part, "ab" if offset else "wb") as out:
            while chunk := resp.read(CHUNK):
                out.write(chunk)
                done += len(chunk)
                pct = int(100 * done / total) if total else -1
                if pct != last_pct and pct % 5 == 0:
                    print(f"    {pct}% ({done / 1e9:.2f} GB)", flush=True)
                    last_pct = pct
    return _size(part)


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
