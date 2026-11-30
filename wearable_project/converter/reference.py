"""
Wearable Data Processing and Modeling project
Byte- and row-level regression check of a converted export against an earlier legacy export.
File level, for every participant month present in the reference export:

* ``identical``: the converted file is byte-identical;
* ``expected_identical_but_differs``: same row ids with the same ``updated_at`` in both, yet different bytes;
* ``changed``: rows were added, removed or updated in the database since the reference export (legitimate);
* ``missing_in_converted``: the month disappeared. The native processors' strict-cumulative policy blocks such
  participants, so they are listed explicitly.

Row level, per participant, over every file that is not byte-identical (a byte-identical file proves its rows are
present, unchanged and in the same month, and a row that moves makes both of its month files differ):

* ``rows_unchanged``: same id, ``updated_at``, month and all nine fields;
* ``rows_same_updated_at_but_different``: same id and ``updated_at`` but a different month or different fields. The
  database did not report a change, so this indicates a converter defect (or an update within the same second) and
  is listed with examples;
* ``rows_updated`` / ``rows_moved``: ``updated_at`` changed, same month / different month (legitimate);
* ``rows_deleted`` / ``rows_added``: ids present in only one of the two exports.
"""


from __future__ import annotations
import csv
import hashlib
import io
import multiprocessing as mp
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from tqdm import tqdm
from wearable_project.converter._fs import atomic_write_json, raise_csv_field_limit
from wearable_project.converter.workspace import WORK_DIRNAME, Workspace


MONTH_RE = re.compile(r"^\d{4}-\d{1,2}\.csv$")
DEFECT_KEYS = ("expected_identical_but_differs", "rows_same_updated_at_but_different")


def _row_digest(fields: list[str]) -> str:
    digest = hashlib.sha256()
    for text in fields:
        raw = text.encode("utf-8", "surrogatepass")
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)
    return digest.hexdigest()


def _rows(raw: bytes) -> dict[str, tuple[str, str]]:
    """``{id: (updated_at, digest of all fields)}`` for one legacy month file. A repeated id is an error."""

    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    header = next(reader, [])
    i_id, i_up = header.index("id"), header.index("updated_at")
    rows: dict[str, tuple[str, str]] = {}
    for row in reader:
        if row[i_id] in rows:
            raise ValueError(f"id {row[i_id]} appears twice in one month file")
        rows[row[i_id]] = (row[i_up], _row_digest(row))
    return rows


def _first_difference(a: bytes, b: bytes) -> str:
    la, lb = a.split(b"\r\n"), b.split(b"\r\n")
    for n, (x, y) in enumerate(zip(la, lb)):
        if x != y:
            return f"line {n + 1}: reference={x[:160]!r} converted={y[:160]!r}"
    return f"line counts differ ({len(la)} vs {len(lb)})"


def compare_participant(reference_dir: str, converted_dir: str) -> dict[str, Any]:
    raise_csv_field_limit()
    ref, new = Path(reference_dir), Path(converted_dir)
    ref_files = {name for name in os.listdir(ref) if MONTH_RE.match(name)}
    new_files = {name for name in os.listdir(new) if MONTH_RE.match(name)} if new.is_dir() else set()
    stats: Counter = Counter()
    examples: list[str] = []
    missing_months: list[str] = []
    ref_rows: dict[str, tuple[str, str, str]] = {}
    new_rows: dict[str, tuple[str, str, str]] = {}

    def collect(target: dict[str, tuple[str, str, str]], rows: dict[str, tuple[str, str]], month: str,
                label: str) -> None:
        for row_id, (updated, digest) in rows.items():
            if row_id in target:
                stats[f"{label}_id_in_two_months"] += 1
            target[row_id] = (month, updated, digest)

    for name in sorted(ref_files):
        a = (ref / name).read_bytes()
        stats["reference_files"] += 1
        if name not in new_files:
            stats["missing_in_converted"] += 1
            missing_months.append(name)
            collect(ref_rows, _rows(a), name, "reference")
            continue
        b = (new / name).read_bytes()
        if a == b:
            stats["identical"] += 1
            continue
        ra, rb = _rows(a), _rows(b)
        collect(ref_rows, ra, name, "reference")
        collect(new_rows, rb, name, "converted")
        if {k: v[0] for k, v in ra.items()} == {k: v[0] for k, v in rb.items()}:
            stats["expected_identical_but_differs"] += 1
            if len(examples) < 3:
                examples.append(f"{ref.name}/{name}: {_first_difference(a, b)}")
        else:
            stats["changed"] += 1
    for name in sorted(new_files - ref_files):
        stats["new_months_in_converted"] += 1
        collect(new_rows, _rows((new / name).read_bytes()), name, "converted")
    counts = Counter()
    suspicious: list[tuple[str, str, str, str]] = []
    for row_id, (month, updated, digest) in ref_rows.items():
        if row_id not in new_rows:
            counts["rows_deleted"] += 1
            continue
        new_month, new_updated, new_digest = new_rows[row_id]
        if new_updated == updated:
            if new_month == month and new_digest == digest:
                counts["rows_unchanged"] += 1
            else:
                counts["rows_same_updated_at_but_different"] += 1
                if len(suspicious) < 5:
                    suspicious.append((ref.name, row_id, month, new_month))
        elif new_month != month:
            counts["rows_moved"] += 1
        else:
            counts["rows_updated"] += 1
    counts["rows_added"] = sum(1 for i in new_rows if i not in ref_rows)
    for key in ("rows_unchanged", "rows_same_updated_at_but_different", "rows_updated", "rows_moved",
                "rows_deleted", "rows_added"):
        stats[key] += counts[key]
    deleted = sorted((i for i in ref_rows if i not in new_rows), key=int)
    return {
        "participant": ref.name, "stats": dict(stats), "examples": examples, "missing_months": missing_months,
        "deleted_examples": [(ref.name, i, ref_rows[i][0]) for i in deleted[:5]],
        "suspicious_rows": suspicious,
    }


def compare_with_reference(reference_export: Path, output_dir: Path, *, workers: int = 8,
                           progress: bool = True) -> dict[str, Any]:
    reference_export = Path(reference_export).absolute(); output_dir = Path(output_dir).absolute()
    converted = {e.name for e in os.scandir(output_dir) if e.is_dir() and e.name != WORK_DIRNAME}
    reference = {
        e.name for e in os.scandir(reference_export)
        if e.is_dir() and any(MONTH_RE.match(n) for n in os.listdir(e.path))
    }
    stats: Counter = Counter()
    examples: list[str] = []
    deleted_examples: list[Any] = []
    suspicious: list[Any] = []
    blocked: dict[str, list[str]] = {}
    jobs = sorted(reference & converted)
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(compare_participant, str(reference_export / p), str(output_dir / p)) for p in jobs]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Comparing with reference", disable=not progress):
            result = future.result()
            stats.update(result["stats"])
            examples.extend(result["examples"])
            deleted_examples.extend(result["deleted_examples"])
            suspicious.extend(result["suspicious_rows"])
            if result["missing_months"]:
                blocked[result["participant"]] = result["missing_months"]
    report = {
        "reference_export": str(reference_export),
        "participants_with_data_in_reference": len(reference),
        "participants_only_in_reference": sorted(reference - converted),
        "participants_only_in_converted": len(converted - reference),
        "participants_compared": len(jobs),
        "files": dict(stats),
        "defects_suspected": int(sum(stats.get(key, 0) for key in DEFECT_KEYS)),
        "expected_identical_but_differs_examples": examples[:50],
        "same_updated_at_but_different_examples": [list(x) for x in sorted(suspicious)[:50]],
        "deleted_row_examples": [list(x) for x in sorted(deleted_examples)[:50]],
        "participants_with_missing_months": blocked,
    }
    atomic_write_json(Workspace(output_dir).root / "reference_comparison.json", report)
    return report
