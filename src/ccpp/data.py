"""Download, verify and read the UCI Combined Cycle Power Plant data.

The data are not part of the repository. The notebook downloads them once from the UCI
Machine Learning Repository, checks the SHA-256 of the spreadsheet against the value below,
and keeps it under ``data/`` for the next run.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/294/combined+cycle+power+plant.zip"
MEMBER = "CCPP/Folds5x2_pp.xlsx"
SHA256 = "ccd490981db2a2f079963b3d9f0aea30d9d338900a0285428dfc6385396f4651"

FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
LABELS = {
    "AT": "Ambient temperature (°C)",
    "V": "Exhaust vacuum (cm Hg)",
    "AP": "Ambient pressure (mbar)",
    "RH": "Relative humidity (%)",
    "PE": "Net electrical output (MW)",
}


def sha256(content: bytes) -> str:
    """The SHA-256 of ``content`` as a hexadecimal string."""
    return hashlib.sha256(content).hexdigest()


def fetch(
    destination: Path,
    *,
    url: str = URL,
    member: str = MEMBER,
    expected_sha256: str = SHA256,
    timeout: float = 60.0,
) -> Path:
    """Download the archive at ``url`` and save its ``member`` to ``destination``.

    Nothing is downloaded if ``destination`` already holds a file with the expected checksum.
    A downloaded file with any other checksum is rejected and not written.
    """
    if destination.is_file() and sha256(destination.read_bytes()) == expected_sha256:
        return destination
    with urllib.request.urlopen(url, timeout=timeout) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        content = zipped.read(member)
    actual = sha256(content)
    if actual != expected_sha256:
        raise ValueError(
            f"checksum mismatch for {member}: expected {expected_sha256}, got {actual}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    partial.write_bytes(content)
    partial.replace(destination)
    return destination


def read_sheets(path: Path) -> dict[str, pd.DataFrame]:
    """Every sheet of the spreadsheet, by sheet name."""
    sheets: dict[str, pd.DataFrame] = pd.read_excel(path, sheet_name=None)
    return sheets


def same_rows(frames: Sequence[pd.DataFrame]) -> bool:
    """Whether all frames hold exactly the same rows, duplicates included, in any order."""
    if not frames:
        raise ValueError("need at least one frame")
    columns = list(frames[0].columns)

    def canonical(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.sort_values(columns).reset_index(drop=True)

    first = canonical(frames[0])
    return all(
        list(frame.columns) == columns and canonical(frame).equals(first) for frame in frames[1:]
    )
