"""
Wearable Data Processing and Modeling project
Orchestration of the chunk converter: partition -> reconcile -> assemble -> finalize.
The run is resumable: every pass records completion markers in ``<output>/.converter`` and a rerun with the same
input inventory and settings continues where it stopped. ``manifest.json`` is written only after the final checks:
every planned participant published with a matching record, no unexpected entries in the output root, and every
source chunk re-hashed to prove the input did not change during the conversion.
"""


from __future__ import annotations
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable
from tqdm import tqdm
from wearable_project import __version__
from wearable_project.converter._fs import (
    atomic_write_json, canonical_json, new_directory, read_json, remove_tree, sha256_bytes, sha256_file,
)
from wearable_project.converter.assemble import assemble_bucket
from wearable_project.converter.contract import CONVERTER_VERSION, DEFAULT_BUCKETS, ConverterError, OutputConflictError
from wearable_project.converter.dedup import reconcile
from wearable_project.converter.partition import partition_chunk
from wearable_project.converter.workspace import (
    WORK_DIRNAME, ChunkInfo, Workspace, WorkspaceLock, inventory_chunks, now_utc, open_workspace,
)


def _pool(workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))


def _run_parallel(fn: Callable[..., Any], jobs: list[tuple[Any, ...]], workers: int, desc: str,
                  progress: bool) -> list[Any]:
    results: list[Any] = []
    if workers <= 1:
        for job in tqdm(jobs, desc=desc, disable=not progress):
            results.append(fn(*job))
        return results
    with _pool(workers) as pool:
        futures = {pool.submit(fn, *job): job for job in jobs}
        try:
            for future in tqdm(as_completed(futures), total=len(futures), desc=desc, disable=not progress):
                results.append(future.result())
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return results


def _clean_transient(workspace: Workspace) -> None:
    for directory in (workspace.stage, workspace.trash):
        for entry in list(directory.iterdir()):
            remove_tree(entry)
    for temporary in workspace.partition.glob("b*/.chunk_*"):
        temporary.unlink()


def _hash_chunk(input_dir: str, chunk: dict[str, Any]) -> tuple[str, str, int, int]:
    path = Path(input_dir) / chunk["name"]
    stat = path.stat()
    return chunk["name"], sha256_file(path), stat.st_size, stat.st_mtime_ns


def convert(input_dir: Path, output_dir: Path, *, workers: int = 8, buckets: int = DEFAULT_BUCKETS,
            keep_work: bool = False, progress: bool = True) -> dict[str, Any]:
    started = time.monotonic()
    input_dir = Path(input_dir).absolute()
    if buckets < 1:
        raise ConverterError("buckets must be positive")
    chunks = inventory_chunks(input_dir)
    workspace, resumed = open_workspace(input_dir, output_dir, chunks, buckets)
    with WorkspaceLock(workspace):
        return _convert_locked(input_dir, workspace, chunks, resumed, workers=workers, buckets=buckets,
                               keep_work=keep_work, progress=progress, started=started)


def _convert_locked(input_dir: Path, workspace: Workspace, chunks: list[ChunkInfo], resumed: bool, *, workers: int,
                    buckets: int, keep_work: bool, progress: bool, started: float) -> dict[str, Any]:
    _clean_transient(workspace)
    work_root = str(workspace.root)
    inventory = {item.name: item for item in chunks}

    # Pass 1: partition.
    partition_records = _run_parallel(
        partition_chunk, [(str(input_dir), work_root, asdict(item), buckets) for item in chunks],
        workers, "Partitioning chunks", progress,
    )
    by_chunk = {record["chunk"]: record for record in partition_records}
    if set(by_chunk) != set(inventory):
        raise ConverterError("partition records do not cover the chunk inventory")
    source_rows = sum(record["rows"] for record in partition_records)

    # Pass 2: reconcile duplicated ids and plan the output.
    reconciliation = reconcile(workspace, buckets, source_rows)

    # Pass 3: assemble buckets.
    bucket_stats = _run_parallel(
        assemble_bucket, [(work_root, bucket) for bucket in range(buckets)], workers, "Writing participants", progress,
    )

    # Final checks.
    import pandas as pd

    plan = pd.read_parquet(workspace.plan_file)
    planned = {str(int(pid)) for pid in plan["participant_id"]}
    entries = {entry.name for entry in os.scandir(workspace.output)}
    unexpected = sorted(entries - planned - {WORK_DIRNAME})
    missing = sorted(planned - entries)
    if unexpected or missing:
        raise ConverterError(f"output root mismatch: unexpected {unexpected[:10]}, missing {missing[:10]}")
    records = {}
    for pid in plan["participant_id"].astype(int):
        record_path = workspace.record_path(pid)
        if not record_path.is_file():
            raise ConverterError(f"participant {pid} has no publication record")
        records[str(pid)] = read_json(record_path)
    written_rows = sum(record["rows"] for record in records.values())
    if written_rows != reconciliation["unique_ids"]:
        raise ConverterError(f"wrote {written_rows:,} rows, expected {reconciliation['unique_ids']:,}")
    rehash = _run_parallel(
        _hash_chunk, [(str(input_dir), asdict(item)) for item in chunks], workers, "Re-hashing source chunks", progress,
    )
    for name, digest, size, mtime in rehash:
        if (digest, size, mtime) != (by_chunk[name]["sha256"], inventory[name].size_bytes, inventory[name].mtime_ns):
            raise OutputConflictError(f"source chunk {name} changed during the conversion")
    files = sum(len(record["files"]) for record in records.values())
    manifest = {
        "converter_version": CONVERTER_VERSION,
        "package_version": __version__,
        "identity": read_json(workspace.run_file)["identity"],
        "finished_at": now_utc(),
        "resumed": resumed,
        "source": {
            "input_dir": str(input_dir), "chunks": len(chunks), "rows": source_rows,
            "bytes": sum(item.size_bytes for item in chunks),
            "chunk_sha256": {name: by_chunk[name]["sha256"] for name in sorted(by_chunk)},
        },
        "reconciliation": reconciliation,
        "output": {
            "participants": len(records), "files": files, "rows": written_rows,
            "records_sha256": sha256_bytes(canonical_json(records).encode("utf-8")),
        },
        "buckets": {"count": buckets, "rebuilt_participants": sum(s["rebuilt"] for s in bucket_stats),
                    "skipped_participants": sum(s["skipped"] for s in bucket_stats)},
        "wall_clock_seconds_this_run": round(time.monotonic() - started, 1),
    }
    # Retire the shuffle files with one atomic rename before the manifest is written: a crash at any point leaves
    # either a complete partition directory (resume reuses it) or none (resume re-partitions), never a partial one.
    retired = None
    if not keep_work:
        retired = new_directory(workspace.trash, prefix="partition-")
        os.replace(workspace.partition, retired / "partition")
    atomic_write_json(workspace.manifest, manifest)
    if retired is not None:
        remove_tree(retired)
    return manifest
