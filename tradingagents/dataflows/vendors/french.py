"""Daily factor returns from the Kenneth French data library.

Moved from LangAlpha's nyu_risk pack (``refresh.py``, Apache-2.0).
"""

from __future__ import annotations

import io
import urllib.request
import zipfile

import pandas as pd

#: Daily factor returns from the Kenneth French data library, in percent.
FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{}_CSV.zip"
FRENCH_FILES = ("F-F_Research_Data_5_Factors_2x3_daily", "F-F_Momentum_Factor_daily")
FACTORS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")


def parse_french_csv(text: str) -> pd.DataFrame:
    """The daily table of a Kenneth French CSV (``YYYYMMDD, v1, v2...`` under a
    header line), as decimals; the annual tables and notes around it are left out."""
    rows, columns = [], None
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if columns is None:
            if len(cells) > 1 and cells[0] == "" and all(cells[1:]):
                columns = cells[1:]
            continue
        if len(cells) != len(columns) + 1 or not (
            len(cells[0]) == 8 and cells[0].isdigit()
        ):
            if rows:
                break
            continue
        rows.append([pd.Timestamp(cells[0])] + [float(c) / 100.0 for c in cells[1:]])
    frame = pd.DataFrame(rows, columns=["date", *(columns or [])]).set_index("date")
    return frame.rename(columns={"MOM": "Mom", "Mom   ": "Mom"})


def fetch_french_factors(start: str) -> pd.DataFrame | None:
    """Fama-French five factors and momentum, daily, from ``start``; None when
    the library cannot be reached (the refresh goes on without factors)."""
    frames = []
    try:
        for name in FRENCH_FILES:
            req = urllib.request.Request(
                FRENCH_URL.format(name), headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                archive = zipfile.ZipFile(io.BytesIO(resp.read()))
            frames.append(
                parse_french_csv(archive.read(archive.namelist()[0]).decode("latin1"))
            )
    except Exception:  # noqa: BLE001 - factors are optional
        return None
    out = pd.concat(frames, axis=1, join="inner")
    keep = [c for c in FACTORS if c in out.columns]
    return out.loc[out.index >= pd.Timestamp(start), keep]
