"""FRED (Federal Reserve Bank of St. Louis).

Two routes to the same observations:

* **API** (api.stlouisfed.org), which needs ``FRED_API_KEY`` in ``.env``. Per series we store
  three artifacts: observations, series metadata (title, units, notes, last update) and tags
  (FRED's copyright tags, see data/SOURCES.md §3.1). The pinned research cache is built from
  this route.
* **Public graph CSV** (fred.stlouisfed.org/graph/fredgraph.csv), which needs no key and
  serves observations only. ml-study-v1 reads FRED this way, and live mode does when no key
  is set. The CSV rows are wrapped in the JSON shape ``parse`` reads, so one parser serves
  both routes.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import zipfile

from wsl.data.cache import RawCache
from wsl.data.http import Http
from wsl.data.registry import SeriesSpec
from wsl.data.sources.base import Artifact, Parsed, concat_obs, obs_frame

API = "https://api.stlouisfed.org/fred"
KEY_ENV = "FRED_API_KEY"
CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
# Written beside the URL wherever bytes from the CSV route are recorded (live forecast and
# score files), because the SHA-256 there is of the wrapped rows, not of the CSV as served.
CSV_NOTE = ("FRED public graph CSV, no API key; the SHA-256 is of the rows as stored "
            '({"observations": [...]} JSON), not of the CSV file')
# The two series live mode needs, from the Board of Governors releases FRED republishes.
# Used only when the public CSV does not answer (it times out from some networks, including
# GitHub-hosted runners). The column is chosen by its official id, not by position.
H15_URL = ("https://www.federalreserve.gov/datadownload/Output.aspx?rel=H15"
           "&series=bf17364827e38702b42a58cf8eaa3f78&lastobs=&from=&to=&filetype=csv"
           "&label=include&layout=seriescolumn")
H15_COLUMN = {"DGS2": "RIFLGFCY02_N.B"}
H10_URL = "https://www.federalreserve.gov/datadownload/Output.aspx?rel=H10&filetype=zip"
H10_SERIES = {"DEXCAUS": "RXI_N.B.CA"}
# A missing H.10 observation is stored as -9999. It is never a real rate.
_H10_MISSING = "-9999"
UPSTREAM_NOTE = ("Board of Governors release, the series FRED publishes under this name "
                 "(H.15 column RIFLGFCY02_N.B for DGS2, H.10 series RXI_N.B.CA for DEXCAUS). "
                 "Used because FRED's public CSV did not answer. The SHA-256 is of the rows as "
                 'stored ({"observations": [...]} JSON), not of the Board\'s file')
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_OBS_TAG = re.compile(r"<frb:Obs\b([^>]*)/>")
_ATTR = re.compile(r'(\w+)="([^"]*)"')


class FredCsvError(RuntimeError):
    """FRED's public CSV did not contain what was asked for."""


def _art(kind: str, key: str, endpoint: str, extra: dict[str, str] | None = None) -> Artifact:
    return Artifact(
        key=f"fred/{kind}/{key}",
        url=f"{API}/{endpoint}",
        ext="json",
        params={"series_id": key, "file_type": "json", **(extra or {})},
        requires_env=KEY_ENV,
        secret_params={"api_key": KEY_ENV},
    )


def artifacts(specs: list[SeriesSpec]) -> list[Artifact]:
    out: list[Artifact] = []
    for s in specs:
        out.append(_art("observations", s.key, "series/observations",
                        {"observation_start": "1900-01-01"}))
        out.append(_art("series", s.key, "series"))
        out.append(_art("tags", s.key, "series/tags"))
    return out


def observations_key(series_key: str) -> str:
    """The raw-cache key of a series' observations, whichever route fetched them."""
    return f"fred/observations/{series_key}"


def observations_from_csv(content: bytes, series_key: str) -> bytes:
    """Wrap FRED's graph CSV for one series in the JSON shape ``parse`` reads.

    Nothing is filled or dropped: a blank value becomes FRED's "." (missing), as the API
    reports it. Anything that is not the CSV for this series raises, so a challenge page, a
    wrong series or a half-written file can never be read as data.
    """
    text = content.decode("utf-8-sig")
    if text.lstrip().startswith("<"):
        raise FredCsvError(f"FRED returned HTML for {series_key}")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise FredCsvError(f"FRED returned an empty file for {series_key}")
    header = [c.strip().strip('"') for c in lines[0].split(",")]
    if len(header) != 2 or header[1].upper() != series_key.upper():
        raise FredCsvError(f"unexpected CSV header for {series_key}: {lines[0]!r}")
    obs = []
    found = 0
    for line in lines[1:]:
        date, comma, val = line.partition(",")
        date, val = date.strip(), val.strip().strip('"')
        missing = val in {"", "."}
        if not comma or not _DATE.fullmatch(date) or not (missing or _is_number(val)):
            raise FredCsvError(f"unexpected CSV row for {series_key}: {line!r}")
        found += not missing
        obs.append({"date": date, "value": "." if missing else val})
    if not found:
        raise FredCsvError(f"FRED returned no observations for {series_key}")
    return json.dumps({"observations": obs}).encode()


def _is_number(text: str) -> bool:
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def fetch_observations_csv(http: Http, series_key: str) -> tuple[bytes, str]:
    """One series from the public CSV route: (wrapped observations, the URL they came from)."""
    got = http.get(CSV_URL, params={"id": series_key})
    return observations_from_csv(got.content, series_key), f"{CSV_URL}?id={series_key}"


def _rows_as_json(obs: list[dict[str, str]], series_key: str) -> bytes:
    if not any(row["value"] != "." for row in obs):
        raise FredCsvError(f"no observations for {series_key}")
    return json.dumps({"observations": obs}).encode()


def observations_from_h15(content: bytes, series_key: str) -> bytes:
    """One column of the Board's H.15 CSV, in the JSON shape ``parse`` reads.

    The column is the official id in ``H15_COLUMN`` (for DGS2, ``RIFLGFCY02_N.B``). A blank
    cell becomes FRED's ".". HTML, a missing column, or a column that is not a percent rate
    at multiplier 1 is rejected.
    """
    code = H15_COLUMN.get(series_key)
    if code is None:
        raise FredCsvError(f"no H.15 column for {series_key}")
    text = content.decode("utf-8-sig")
    if text.lstrip().startswith("<") or not text.strip():
        raise FredCsvError(f"H.15 did not return a CSV for {series_key}")
    rows = list(csv.reader(io.StringIO(text)))
    col = next((i for row in rows for i, cell in enumerate(row) if code in cell), None)
    if col is None:
        raise FredCsvError(f"H.15 file has no column {code}")
    for row in rows:
        label = row[0].strip().rstrip(":") if row else ""
        cell = row[col].strip() if col < len(row) else ""
        if label == "Unit" and "Percent" not in cell:
            raise FredCsvError(f"H.15 column {code} is not a percent yield")
        if label == "Multiplier" and cell not in {"1", "1.0"}:
            raise FredCsvError(f"H.15 column {code} has multiplier {cell!r}")
    obs: list[dict[str, str]] = []
    for row in rows:
        if not row or not _DATE.fullmatch(row[0].strip()):
            continue
        cell = row[col].strip() if col < len(row) else ""
        missing = cell in {"", ".", "ND", _H10_MISSING}
        if not missing and not _is_number(cell):
            raise FredCsvError(f"unexpected H.15 value for {series_key}: {cell!r}")
        obs.append({"date": row[0].strip(), "value": "." if missing else cell})
    return _rows_as_json(obs, series_key)


def observations_from_h10_zip(content: bytes, series_key: str) -> bytes:
    """The Board's H.10 daily rate for one currency, in the JSON shape ``parse`` reads.

    ``OBS_STATUS`` other than ``A``, and the Board's missing sentinel ``-9999``, become
    FRED's ".". A zip that does not contain the named series is rejected.
    """
    name = H10_SERIES.get(series_key)
    if name is None:
        raise FredCsvError(f"no H.10 series for {series_key}")
    if not content.startswith(b"PK"):
        raise FredCsvError(f"H.10 did not return a zip for {series_key}")
    try:
        package = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise FredCsvError(f"H.10 zip for {series_key} could not be read") from exc
    xml_name = next((n for n in package.namelist() if n.endswith("H10_data.xml")), None)
    if xml_name is None:
        raise FredCsvError("H.10 zip has no H10_data.xml")
    xml = package.read(xml_name).decode("utf-8")
    marker = f'SERIES_NAME="{name}"'
    start = xml.find(marker)
    if start < 0:
        raise FredCsvError(f"H.10 zip has no series {name}")
    end = xml.find("</kf:Series>", start)
    if end < 0:
        raise FredCsvError(f"H.10 series {name} is incomplete")
    block = xml[start:end]
    obs: list[dict[str, str]] = []
    for tag in _OBS_TAG.finditer(block):
        attrs = dict(_ATTR.findall(tag.group(1)))
        day, status, val = attrs.get("TIME_PERIOD", ""), attrs.get("OBS_STATUS", ""), \
            attrs.get("OBS_VALUE", "")
        if not _DATE.fullmatch(day):
            raise FredCsvError(f"unexpected H.10 date for {series_key}: {day!r}")
        missing = status != "A" or val in {"", ".", "ND", _H10_MISSING}
        if not missing and not _is_number(val):
            raise FredCsvError(f"unexpected H.10 value for {series_key}: {val!r}")
        obs.append({"date": day, "value": "." if missing else val})
    return _rows_as_json(obs, series_key)


def fetch_observations_upstream(http: Http, series_key: str) -> tuple[bytes, str]:
    """The Board's own file for a series FRED publishes. (wrapped rows, source URL)."""
    if series_key in H15_COLUMN:
        got = http.get(H15_URL)
        return observations_from_h15(got.content, series_key), H15_URL
    if series_key in H10_SERIES:
        got = http.get(H10_URL)
        return observations_from_h10_zip(got.content, series_key), H10_URL
    raise FredCsvError(f"no Board of Governors fallback for {series_key}")


def parse(specs: list[SeriesSpec], cache: RawCache) -> Parsed:
    frames, artifact_of = [], {}
    for s in specs:
        key = observations_key(s.key)
        content, _ = cache.read(key)
        rows = json.loads(content)["observations"]
        # FRED marks missing observations (e.g. market holidays) with ".".
        values = [None if r["value"] == "." else r["value"] for r in rows]
        frames.append(obs_frame(s.id, [r["date"] for r in rows], values))
        artifact_of[s.id] = key
    return Parsed(obs=concat_obs(frames), artifact_of=artifact_of)
