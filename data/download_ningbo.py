"""Fetch the official Ningbo source records from the public AWS mirror."""

from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import local

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

BASE = "https://physionet-open.s3.amazonaws.com/ecg-arrhythmia/1.0.0/"
FILE = re.compile(r"WFDBRecords/\d+/\d+/JS(\d{5})\.(hea|mat)")
THREAD = local()


def fetch(path: str) -> bytes:
    if not hasattr(THREAD, "session"):
        THREAD.session = requests.Session()
        retry = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        THREAD.session.mount(BASE, HTTPAdapter(max_retries=retry))
    response = THREAD.session.get(BASE + path, timeout=(10, 60))
    response.raise_for_status()
    return response.content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    manifest = fetch("SHA256SUMS.txt").decode()
    matches = {}
    for line in manifest.splitlines():
        checksum, path = line.split(maxsplit=1)
        match = FILE.fullmatch(path)
        if match and 10_647 <= int(match[1]) <= 45_551:
            matches[Path(path).name] = (checksum, path)
    if len(matches) != 2 * 34_905:
        raise ValueError(f"unexpected number of Ningbo source files: {len(matches)}")

    args.directory.mkdir(parents=True, exist_ok=True)

    def download(item: tuple[str, tuple[str, str]]) -> None:
        name, (checksum, path) = item
        destination = args.directory / name
        if destination.is_file() and sha256(destination.read_bytes()).hexdigest() == checksum:
            return
        content = fetch(path)
        if sha256(content).hexdigest() != checksum:
            raise ValueError(f"checksum mismatch for {path}")
        temp = destination.with_suffix(destination.suffix + ".part")
        temp.write_bytes(content)
        temp.replace(destination)

    with ThreadPoolExecutor(max_workers=24) as workers:
        for count, _ in enumerate(workers.map(download, matches.items()), 1):
            if count % 2000 == 0:
                print(f"{count}/{len(matches)} files verified", flush=True)

    print(f"All {len(matches)} Ningbo source files verified", flush=True)


if __name__ == "__main__":
    main()
