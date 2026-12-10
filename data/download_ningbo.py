"""Fetch and verify the Ningbo subset of PhysioNet ECG Arrhythmia v1.0.0."""

from __future__ import annotations

import argparse
import re
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import requests

BASE = "https://physionet-open.s3.amazonaws.com/ecg-arrhythmia/"
FILE = re.compile(r"(?:.*/)?WFDBRecords/\d+/\d+/JS(\d{5})\.(hea|mat)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    archive = args.directory.parent / "ecg-arrhythmia-1.0.0.zip"
    if not archive.is_file():
        temporary = archive.with_suffix(".zip.part")
        with requests.get(BASE + archive.name, stream=True, timeout=(10, 120)) as response:
            response.raise_for_status()
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                    handle.write(chunk)
        temporary.replace(archive)

    response = requests.get(BASE + "1.0.0/SHA256SUMS.txt", timeout=(10, 120))
    response.raise_for_status()
    checksums = {
        Path(path).name: checksum
        for checksum, path in (line.split(maxsplit=1) for line in response.text.splitlines())
        if FILE.fullmatch(path)
    }
    with ZipFile(archive) as release:
        members = [
            name
            for name in release.namelist()
            if (match := FILE.fullmatch(name)) and 10_647 <= int(match[1]) <= 45_551
        ]
        if len(members) != 2 * 34_905 or len({Path(name).name for name in members}) != len(members):
            raise ValueError(f"unexpected Ningbo file inventory: {len(members)}")

        for count, name in enumerate(members, 1):
            destination = args.directory / Path(name).name
            content = release.read(name)
            if sha256(content).hexdigest() != checksums[destination.name]:
                raise ValueError(f"checksum mismatch for {name}")
            temporary = destination.with_suffix(destination.suffix + ".part")
            temporary.write_bytes(content)
            temporary.replace(destination)
            if count % 5000 == 0:
                print(f"{count}/{len(members)} files verified", flush=True)

    print(f"All {len(members)} Ningbo source files verified", flush=True)


if __name__ == "__main__":
    main()
