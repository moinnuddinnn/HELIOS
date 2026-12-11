"""Provenance-preserving, bounded-memory data imports."""

import csv
import hashlib
import heapq
import io
import math
import tarfile
from contextlib import contextmanager
from pathlib import Path

ALIBABA_URL = (
    "https://aliopentrace.oss-cn-beijing.aliyuncs.com/"
    "v2020GPUTraces/pai_job_table.tar.gz"
)
ALIBABA_SHA256 = "5aad7f7caac501136d14ed6a48e40546f825d7b0617a3a4f337e2348fe0a6cb0"
EMBER_URL = (
    "https://files.ember-energy.org/public-downloads/"
    "india_monthly_full_release_long_format.csv"
)
JOB_COLUMNS = ("job_name", "inst_id", "user", "status", "start_time", "end_time")


def sha256_file(path):
    """Hash a source file without reading it all into memory."""
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@contextmanager
def job_text(path):
    """Read a CSV or its named tar member without extracting files."""
    path = Path(path)
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive:
            members = [
                item
                for item in archive.getmembers()
                if item.isfile() and Path(item.name).name == "pai_job_table.csv"
            ]
            if len(members) != 1:
                raise ValueError("Expected exactly one pai_job_table.csv member")
            with (
                archive.extractfile(members[0]) as binary,
                io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as text,
            ):
                yield text
    else:
        with path.open(encoding="utf-8-sig", newline="") as text:
            yield text


def import_alibaba(path, limit=10000):
    """Keep earliest N valid completed jobs, independent of file ordering."""
    if limit < 1:
        raise ValueError("Limit must be positive")
    heap = []
    scanned = rejected = valid = 0
    with job_text(path) as text:
        reader = csv.reader(text)
        for row_number, row in enumerate(reader, 1):
            if row_number == 1 and tuple(row) == JOB_COLUMNS:
                continue
            scanned += 1
            if len(row) != len(JOB_COLUMNS) or row[3].strip() != "Terminated":
                rejected += 1
                continue
            try:
                start, end = float(row[4]), float(row[5])
            except ValueError:
                rejected += 1
                continue
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                rejected += 1
                continue
            valid += 1
            # The largest retained start time is at the root of the max heap.
            entry = (-start, -row_number, end)
            if len(heap) < limit:
                heapq.heappush(heap, entry)
            elif entry > heap[0]:
                heapq.heapreplace(heap, entry)
    selected = sorted((-start, -row, end) for start, row, end in heap)
    if not selected:
        raise ValueError("No valid completed jobs found")
    first = selected[0][0]
    records = [
        {
            "source_row": row,
            "arrival_seconds": start - first,
            "observed_job_elapsed_seconds": end - start,
            "data_origin": "PRODUCTION_TRACE",
        }
        for start, row, end in selected
    ]
    return records, {
        "scanned": scanned,
        "valid": valid,
        "rejected": rejected,
        "selection": "earliest_valid_completed_jobs",
    }


def import_ember(path):
    """Retain published carbon-intensity observations, never impute missing ones."""
    records = []
    skipped = 0
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = {name.strip().casefold(): name for name in reader.fieldnames or []}
        area = next(
            (fields[k] for k in ("area", "state", "state/ut", "region") if k in fields),
            None,
        )
        date = next((fields[k] for k in ("date", "month", "year") if k in fields), None)
        if not area or not date or not {"variable", "unit", "value"} <= fields.keys():
            raise ValueError(f"Unsupported Ember CSV columns: {list(fields)}")
        for index, row in enumerate(reader, 2):
            variable = row[fields["variable"]].strip()
            unit = row[fields["unit"]].casefold().replace("₂", "2").replace(" ", "")
            if "intensity" not in variable.casefold() or unit not in {
                "gco2/kwh",
                "gco2e/kwh",
            }:
                skipped += 1
                continue
            try:
                value = float(row[fields["value"]])
            except (ValueError, TypeError):
                skipped += 1
                continue
            if (
                not math.isfinite(value)
                or value < 0
                or not row[area].strip()
                or not row[date].strip()
            ):
                skipped += 1
                continue
            records.append(
                {
                    "source_row": index,
                    "area": row[area].strip(),
                    "period": row[date].strip(),
                    "metric": variable,
                    "source_unit": row[fields["unit"]],
                    "value": value,
                    "data_origin": "RESEARCH_ENERGY_DATA",
                }
            )
    if not records:
        raise ValueError(
            "No matching carbon intensity rows; inspect source schema and units"
        )
    return records, {"skipped_nonmatching_or_invalid": skipped}
