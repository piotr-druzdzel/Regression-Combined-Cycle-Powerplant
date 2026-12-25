"""The README quotes the notebook's results; these tests keep the two in step."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
METRICS = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))


def test_every_number_the_notebook_hands_to_the_readme_is_quoted_there() -> None:
    quoted: dict[str, str] = METRICS["quoted"]
    missing = {key: value for key, value in quoted.items() if value not in README}

    assert not missing, f"the README does not quote these results: {missing}"


def test_every_image_in_the_readme_exists() -> None:
    images = re.findall(r"\]\((images/[^)]+\.png)\)", README)

    assert images, "the README shows no image"
    for image in images:
        assert (ROOT / image).is_file(), image
