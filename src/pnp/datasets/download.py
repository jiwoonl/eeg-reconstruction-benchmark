"""Dataset download and manifest helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import zipfile

import requests


@dataclass(frozen=True)
class DownloadRecord:
    name: str
    url: str
    path: str
    bytes: int
    sha256: str


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_file(
    url: str,
    output_path: str | Path,
    *,
    force: bool = False,
    timeout: int = 60,
) -> DownloadRecord:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if force or not path.exists():
        with requests.get(url, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            tmp = path.with_suffix(path.suffix + ".tmp")
            with tmp.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
            tmp.replace(path)
    return DownloadRecord(
        name=path.name,
        url=url,
        path=str(path),
        bytes=path.stat().st_size,
        sha256=sha256_file(path),
    )


def extract_zip(zip_path: str | Path, output_dir: str | Path) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(out)
        return [out / name for name in archive.namelist()]


def write_manifest(records: list[DownloadRecord], path: str | Path, extra: dict | None = None) -> None:
    payload = {
        "records": [asdict(record) for record in records],
        "extra": extra or {},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_int_list(spec: str | None, default: list[int]) -> list[int]:
    if not spec:
        return list(default)
    values: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            values.extend(range(int(start), int(end) + 1))
        else:
            values.append(int(part))
    return values
