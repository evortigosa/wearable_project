"""
Wearable Data Processing and Modeling project
Pass 3 of the chunk converter: write the legacy ``<participant>/<YYYY-M>.csv`` export, one bucket per worker.
For each participant the full directory is written into ``.converter/stage``, every file is fsynced and hashed from
disk, the row count is checked against the plan, ``export-ended.txt`` is written last, and only then is the directory
published with a single ``rename`` into the output root. A participant directory in the output root is therefore
always complete. A per-participant record (file names, sizes, SHA-256, rows, source chunks) is written after
publication; on resume, a directory without a matching record is rebuilt and atomically replaced.
"""


from __future__ import annotations
import csv
import os
from collections import defaultdict
from pathlib import Path
from typing import Any
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
from wearable_project.converter._fs import (
    atomic_write_json, fsync_path, new_directory, read_json, remove_tree, sha256_file,
)
from wearable_project.converter.contract import (
    CONVERTER_VERSION, CSV_ENCODING, CSV_LINE_TERMINATOR, EXPORT_MARKER, OUTER_COLUMNS, ConverterError,
    LegacyRow, build_legacy_row,
)
from wearable_project.converter.workspace import Workspace


def _bucket_table(workspace: Workspace, bucket: int) -> pa.Table:
    files = sorted(str(path) for path in workspace.bucket_dir(bucket).glob("chunk_*.parquet"))
    if not files:
        return pa.table({})
    return ds.dataset(files, format="parquet").to_table()


def _drop_superseded(table: pa.Table, dropped: pd.DataFrame) -> pa.Table:
    if dropped.empty or table.num_rows == 0:
        return table
    keys = pa.array([f"{c}\x1f{r}" for c, r in zip(dropped["dropped_chunk"], dropped["dropped_row"])], pa.string())
    lineage = pc.binary_join_element_wise(table.column("_chunk"), pc.cast(table.column("_row"), pa.string()), "\x1f")
    keep = pc.invert(pc.is_in(lineage, value_set=keys))
    filtered = table.filter(keep)
    if table.num_rows - filtered.num_rows != len(dropped):
        raise ConverterError(
            f"expected to drop {len(dropped)} superseded versions, dropped {table.num_rows - filtered.num_rows}"
        )
    return filtered


def legacy_rows(table: pa.Table) -> list[LegacyRow]:
    columns = {name: table.column(name).to_pylist() for name in (
        "id", "participant_id", "data_source", "name", "datetime", "data", "collecting_method_version",
        "created_at", "updated_at",
    )}
    rows = []
    for i in range(table.num_rows):
        rows.append(build_legacy_row(
            row_id=columns["id"][i], participant_id=columns["participant_id"][i],
            data_source=columns["data_source"][i], name=columns["name"][i], datetime_value=columns["datetime"][i],
            data=columns["data"][i], collecting_method_version=columns["collecting_method_version"][i],
            created_at=columns["created_at"][i], updated_at=columns["updated_at"][i],
        ))
    return rows


def write_month_file(path: Path, rows: list[LegacyRow]) -> None:
    with path.open("x", encoding=CSV_ENCODING, newline="") as handle:
        writer = csv.writer(handle, lineterminator=CSV_LINE_TERMINATOR)
        writer.writerow(OUTER_COLUMNS)
        for row in rows:
            writer.writerow(row.cells())
        handle.flush()
        os.fsync(handle.fileno())


def build_participant(stage_dir: Path, rows: list[LegacyRow]) -> dict[str, Any]:
    """Write one participant's month files and marker into ``stage_dir``; return the file inventory."""

    by_month: dict[str, list[LegacyRow]] = defaultdict(list)
    for row in rows:
        by_month[row.month_file].append(row)
    files: dict[str, dict[str, Any]] = {}
    for month_file in sorted(by_month):
        month_rows = sorted(by_month[month_file], key=LegacyRow.sort_key)
        ids = [row.row_id for row in month_rows]
        if len(ids) != len(set(ids)):
            raise ConverterError(f"{stage_dir.name}/{month_file}: duplicated id after de-duplication")
        path = stage_dir / month_file
        write_month_file(path, month_rows)
        files[month_file] = {"rows": len(month_rows), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    marker = stage_dir / EXPORT_MARKER
    with marker.open("x", encoding=CSV_ENCODING):
        pass
    fsync_path(marker)
    fsync_path(stage_dir)
    return files


def record_matches(record: dict[str, Any], participant_dir: Path, expected_rows: int) -> bool:
    if record.get("converter_version") != CONVERTER_VERSION or record.get("rows") != expected_rows:
        return False
    expected = set(record.get("files", {})) | {EXPORT_MARKER}
    try:
        present = {entry.name for entry in os.scandir(participant_dir)}
    except FileNotFoundError:
        return False
    if present != expected or (participant_dir / EXPORT_MARKER).stat().st_size != 0:
        return False
    # Sizes first (cheap), then content: a resumed run must never keep a published file that differs from its record.
    if not all((participant_dir / name).stat().st_size == meta["size_bytes"] for name, meta in record["files"].items()):
        return False
    return all(sha256_file(participant_dir / name) == meta["sha256"] for name, meta in record["files"].items())


def publish(workspace: Workspace, stage_dir: Path, participant_id: int) -> None:
    final = workspace.output / str(participant_id)
    if final.exists() or final.is_symlink():
        trash = new_directory(workspace.trash, prefix=f"{participant_id}-")
        os.replace(final, trash / "previous")
        os.replace(stage_dir, final)
        remove_tree(trash)
    else:
        os.replace(stage_dir, final)
    fsync_path(workspace.output)


def assemble_bucket(work_root: str, bucket: int) -> dict[str, Any]:
    """Worker entry point (top-level so it can be used with a spawn pool)."""

    workspace = Workspace(Path(work_root).parent)
    marker = workspace.buckets / f"b{bucket:04d}.json"
    if marker.is_file():
        return read_json(marker)
    plan = pd.read_parquet(workspace.plan_file)
    plan = plan[plan["bucket"] == bucket]
    dedup = pd.read_parquet(workspace.dedup_file)
    dedup = dedup[dedup["bucket"] == bucket]
    table = _drop_superseded(_bucket_table(workspace, bucket), dedup)
    expected = dict(zip(plan["participant_id"].astype(int), plan["rows"].astype(int)))
    present = set(pc.unique(table.column("participant_id")).to_pylist()) if table.num_rows else set()
    if present != set(expected):
        raise ConverterError(f"bucket {bucket}: participants in shuffle files differ from the plan")
    stats = {"bucket": bucket, "participants": 0, "rebuilt": 0, "skipped": 0, "rows": 0, "files": 0}
    for participant_id in sorted(expected):
        stats["participants"] += 1
        participant_dir = workspace.output / str(participant_id)
        record_path = workspace.record_path(participant_id)
        if record_path.is_file() and record_matches(read_json(record_path), participant_dir, expected[participant_id]):
            record = read_json(record_path)
            stats["skipped"] += 1
            stats["rows"] += record["rows"]; stats["files"] += len(record["files"])
            continue
        part = table.filter(pc.equal(table.column("participant_id"), participant_id))
        if part.num_rows != expected[participant_id]:
            raise ConverterError(
                f"participant {participant_id}: {part.num_rows} rows after de-duplication, plan expects "
                f"{expected[participant_id]}"
            )
        rows = legacy_rows(part)
        stage_dir = new_directory(workspace.stage, prefix=f"{participant_id}-")
        try:
            files = build_participant(stage_dir, rows)
            if sum(meta["rows"] for meta in files.values()) != expected[participant_id]:
                raise ConverterError(f"participant {participant_id}: written rows do not match the plan")
            record_path.unlink(missing_ok=True)
            publish(workspace, stage_dir, participant_id)
        except BaseException:
            remove_tree(stage_dir)
            raise
        atomic_write_json(record_path, {
            "participant_id": participant_id, "rows": expected[participant_id], "files": files,
            "source_chunks": sorted(set(part.column("_chunk").to_pylist())),
            "converter_version": CONVERTER_VERSION,
        })
        stats["rebuilt"] += 1; stats["rows"] += expected[participant_id]; stats["files"] += len(files)
    atomic_write_json(marker, stats)
    return stats
