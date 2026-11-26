"""Dataset constants, wavelength mappings, and harmonization rules."""

from __future__ import annotations

# Exact 18-channel order sorted by ascending center wavelength (nm).
# Note: channel letters are NOT in ordinary alphabetical order.
SPECTRAL_CHANNELS: tuple[tuple[str, int], ...] = (
    ("A", 410),
    ("B", 435),
    ("C", 460),
    ("D", 485),
    ("E", 510),
    ("F", 535),
    ("G", 560),
    ("H", 585),
    ("R", 610),
    ("I", 645),
    ("S", 680),
    ("J", 705),
    ("T", 730),
    ("U", 760),
    ("V", 810),
    ("W", 860),
    ("K", 900),
    ("L", 940),
)

CHANNEL_NAMES: tuple[str, ...] = tuple(ch for ch, _ in SPECTRAL_CHANNELS)
CHANNEL_WAVELENGTHS: dict[str, int] = dict(SPECTRAL_CHANNELS)
WAVELENGTHS_NM: tuple[int, ...] = tuple(wl for _, wl in SPECTRAL_CHANNELS)

RAW_MEAN_COLUMNS: tuple[str, ...] = tuple(f"raw_mean_{ch}_{wl}" for ch, wl in SPECTRAL_CHANNELS)
AW_COLUMNS: tuple[str, ...] = tuple(f"aw_{ch}_{wl}" for ch, wl in SPECTRAL_CHANNELS)
ADW_COLUMNS: tuple[str, ...] = tuple(f"adw_{ch}_{wl}" for ch, wl in SPECTRAL_CHANNELS)

EXPECTED_CSV_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "sample_name",
    "variant",
    "status",
    "submitted_by",
    "sub_sample_number",
    "brix_value",
    "sub_sample_notes",
    "row_number",
    "reading_id",
    "received_at",
    "channel_id",
    "device_id",
    *CHANNEL_NAMES,
)

# Maps raw CSV `variant` strings (and filename prefixes) to harmonised varieties.
VARIETY_HARMONISATION: dict[str, str] = {
    "Red guava": "Red guava",
    "Red_guava": "Red guava",
    "White guava": "White guava",
    "White_guava": "White guava",
    "White": "White guava",
    "Thai guava": "Thai guava",
    "Thai_guava": "Thai guava",
    "Thailand": "Thai guava",
    "Thailand guava": "Thai guava",
    "Indian": "Indian",
    "Neelam": "Neelam",
    "Totapuri": "Totapuri",
    "Totapuri-3": "Totapuri",
}

# Small-sample varieties flagged in the brief as statistically uncertain.
UNCERTAIN_VARIETIES: frozenset[str] = frozenset({"Indian", "Thai guava"})

# Explicit pre-modelling reference matching rule:
# Match on identical (device_id, channel_id) and select the latest reference scan
# whose `received_at` timestamp is <= the sample's `received_at` timestamp.
REFERENCE_MATCHING_RULE: str = (
    "Match on exact (device_id, channel_id) and choose the latest available "
    "preceding reference scan with reference.received_at <= sample.received_at; "
    "do not fall back to another device or future reference."
)
