"""Step 1: Dataset loading, reference matching, spectral preparation, and auditing."""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .constants import (
    ADW_COLUMNS,
    AW_COLUMNS,
    CHANNEL_NAMES,
    EXPECTED_CSV_COLUMNS,
    RAW_MEAN_COLUMNS,
    REFERENCE_MATCHING_RULE,
    SPECTRAL_CHANNELS,
    UNCERTAIN_VARIETIES,
    VARIETY_HARMONISATION,
)

FRUIT_FILENAME_RE = re.compile(
    r"^(?P<variety>.+?)__(?P<fruit_num>fruit_\d+)__(?P<subsample>subsample_\d+)\.csv$"
)
REF_FILENAME_RE = re.compile(
    r"^(?P<kind>white|dark)_(?P<date>\d{4}-\d{2}-\d{2})_device_(?P<device>\d+)_channel_(?P<channel>\d+)\.csv$"
)


@dataclass(frozen=True)
class ReferenceScan:
    """Averaged white or dark reference scan with acquisition metadata."""

    kind: str  # "white" or "dark"
    filename: str
    filepath: str
    device_id: str
    channel_id: str
    received_at: datetime
    ref_date: str
    n_readings: int
    original_variant: str
    sub_sample_notes: str
    mean_spectrum: dict[str, float]


def _read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV file and return its header fieldnames and row dictionaries."""
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def _check_missing_non_notes(rows: list[dict[str, str]]) -> int:
    """Count empty or missing cell values across all columns except sub_sample_notes."""
    missing = 0
    for row in rows:
        for col, val in row.items():
            if col != "sub_sample_notes" and (val is None or str(val).strip() == ""):
                missing += 1
    return missing

