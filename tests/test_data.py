from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from ccpp import read_sheets, same_rows, sha256
from ccpp.data import SHA256, fetch

MEMBER = "CCPP/readings.xlsx"
CONTENT = b"the spreadsheet"


def archive(tmp_path: Path, content: bytes = CONTENT) -> str:
    """A zip archive like the one UCI serves, as a file:// URL."""
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w") as zipped:
        zipped.writestr(MEMBER, content)
        zipped.writestr("CCPP/Readme.txt", b"not needed")
    return path.as_uri()


def test_the_pinned_checksum_is_a_sha256() -> None:
    assert len(SHA256) == 64
    assert int(SHA256, 16) >= 0


def test_fetch_extracts_the_member_and_checks_its_sha256(tmp_path: Path) -> None:
    destination = tmp_path / "data" / "readings.xlsx"

    path = fetch(destination, url=archive(tmp_path), member=MEMBER, expected_sha256=sha256(CONTENT))

    assert path == destination
    assert destination.read_bytes() == CONTENT
    assert not destination.with_name("readings.xlsx.part").exists()


def test_fetch_refuses_a_file_with_another_checksum_and_writes_nothing(tmp_path: Path) -> None:
    destination = tmp_path / "readings.xlsx"

    with pytest.raises(ValueError, match="checksum mismatch"):
        fetch(destination, url=archive(tmp_path), member=MEMBER, expected_sha256="0" * 64)
    assert not destination.exists()


def test_fetch_does_not_download_again_when_the_cached_file_is_intact(tmp_path: Path) -> None:
    destination = tmp_path / "readings.xlsx"
    destination.write_bytes(CONTENT)
    missing = (tmp_path / "no-such-archive.zip").as_uri()  # any download attempt would fail

    assert fetch(destination, url=missing, member=MEMBER, expected_sha256=sha256(CONTENT)) == (
        destination
    )


def test_fetch_replaces_a_damaged_cached_file(tmp_path: Path) -> None:
    destination = tmp_path / "readings.xlsx"
    destination.write_bytes(b"truncated")

    fetch(destination, url=archive(tmp_path), member=MEMBER, expected_sha256=sha256(CONTENT))

    assert destination.read_bytes() == CONTENT


def test_read_sheets_returns_every_sheet_by_name(tmp_path: Path) -> None:
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"AT": [1.5, 2.5], "PE": [480.0, 470.0]}).to_excel(
            writer, sheet_name="Sheet1", index=False
        )
        pd.DataFrame({"AT": [2.5, 1.5], "PE": [470.0, 480.0]}).to_excel(
            writer, sheet_name="Sheet2", index=False
        )

    sheets = read_sheets(path)

    assert list(sheets) == ["Sheet1", "Sheet2"]
    assert same_rows(list(sheets.values()))


def frame(rows: list[tuple[float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["AT", "PE"])


def test_same_rows_ignores_the_order_of_the_rows() -> None:
    first = frame([(1.0, 480.0), (2.0, 470.0), (2.0, 470.0)])
    shuffled = frame([(2.0, 470.0), (1.0, 480.0), (2.0, 470.0)])

    assert same_rows([first, shuffled, first])


def test_same_rows_counts_duplicates_and_compares_values_and_columns() -> None:
    first = frame([(1.0, 480.0), (2.0, 470.0), (2.0, 470.0)])

    assert not same_rows([first, frame([(1.0, 480.0), (1.0, 480.0), (2.0, 470.0)])])
    assert not same_rows([first, frame([(1.0, 480.0), (2.0, 470.0), (2.0, 470.5)])])
    assert not same_rows([first, first.rename(columns={"PE": "EP"})])
    with pytest.raises(ValueError, match="at least one"):
        same_rows([])
