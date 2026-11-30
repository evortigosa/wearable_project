"""
Wearable Data Processing and Modeling project
Pass 1 of the chunk converter: split every dump chunk into participant buckets.
The dump is not ordered by participant (a participant spans up to hundreds of chunks), so each chunk is read
exactly once and its rows are redistributed into ``participant_id % buckets`` shuffle files. Each shuffle row keeps
its lineage (source chunk and row index) and a content fingerprint used to reconcile duplicated source ids.
The chunk bytes are read once into memory, hashed, and parsed from that same buffer, so the recorded SHA-256 is the
hash of exactly the data that was converted. A chunk whose size or mtime changes while it is read is rejected.
"""


from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Any
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from wearable_project.converter._fs import atomic_write_json, new_temporary_file, read_json, sha256_bytes
from wearable_project.converter.contract import CONVERTER_VERSION, OUTER_COLUMNS, ConverterError, OutputConflictError
from wearable_project.converter.workspace import ChunkInfo, Workspace, validate_chunk_schema


SHUFFLE_SCHEMA = pa.schema([
    ("id", pa.int64()),
    ("participant_id", pa.int64()),
    ("data_source", pa.string()),
    ("name", pa.string()),
    ("datetime", pa.timestamp("us", tz="UTC")),
    ("data", pa.string()),
    ("collecting_method_version", pa.string()),
    ("created_at", pa.timestamp("us", tz="UTC")),
    ("updated_at", pa.timestamp("us", tz="UTC")),
    ("_chunk", pa.string()),
    ("_row", pa.int64()),
    ("_fp", pa.string()),
])


def bucket_of(participant_id: int, buckets: int) -> int:
    return int(participant_id) % int(buckets)


def row_fingerprints(table: pa.Table) -> list[str]:
    """SHA-256 over every output-relevant field at full source precision (timestamps in microseconds)."""

    ids = table.column("id").to_pylist()
    pids = table.column("participant_id").to_pylist()
    sources = table.column("data_source").to_pylist()
    names = table.column("name").to_pylist()
    data = table.column("data").to_pylist()
    versions = table.column("collecting_method_version").to_pylist()
    stamps = [pc.cast(table.column(c), pa.int64()).to_pylist() for c in ("datetime", "created_at", "updated_at")]
    out = []
    for values in zip(ids, pids, sources, names, stamps[0], data, versions, stamps[1], stamps[2]):
        digest = hashlib.sha256()
        for value in values:
            text = str(value).encode("utf-8", "surrogatepass")
            digest.update(len(text).to_bytes(8, "little"))
            digest.update(text)
        out.append(digest.hexdigest())
    return out


def normalize_chunk(table: pa.Table, chunk_name: str) -> pa.Table:
    """Project the dump to the legacy columns with fixed types, add lineage and fingerprints, reject nulls."""

    columns = {}
    for field in SHUFFLE_SCHEMA:
        if field.name.startswith("_"):
            continue
        column = table.column(field.name)
        if column.null_count:
            raise ConverterError(f"{chunk_name}: column {field.name!r} has {column.null_count} null values")
        columns[field.name] = pc.cast(column, field.type, safe=True)
    normalized = pa.table(columns)
    n = normalized.num_rows
    normalized = normalized.append_column("_chunk", pa.array([chunk_name] * n, pa.string()))
    normalized = normalized.append_column("_row", pa.array(range(n), pa.int64()))
    normalized = normalized.append_column("_fp", pa.array(row_fingerprints(normalized), pa.string()))
    if normalized.schema != SHUFFLE_SCHEMA:  # pragma: no cover - defensive
        raise ConverterError(f"{chunk_name}: internal schema mismatch {normalized.schema}")
    if pc.any(pc.less_equal(normalized.column("id"), 0)).as_py() or pc.any(
        pc.less_equal(normalized.column("participant_id"), 0)
    ).as_py():
        raise ConverterError(f"{chunk_name}: non-positive id or participant_id")
    return normalized


def partition_chunk(input_dir: str, work_root: str, chunk: dict[str, Any], buckets: int) -> dict[str, Any]:
    """Worker entry point (top-level so it can be used with a spawn pool)."""

    info = ChunkInfo(**chunk)
    workspace = Workspace(Path(work_root).parent)
    path = Path(input_dir) / info.name
    marker = workspace.partition_done / f"{info.name}.json"
    if marker.is_file():
        done = read_json(marker)
        if (done.get("size_bytes"), done.get("mtime_ns"), done.get("converter_version")) == (
            info.size_bytes, info.mtime_ns, CONVERTER_VERSION
        ):
            return done
    before = path.stat()
    if (before.st_size, before.st_mtime_ns) != (info.size_bytes, info.mtime_ns):
        raise OutputConflictError(f"{path} changed since the conversion inventory was taken")
    payload = path.read_bytes()
    after = path.stat()
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns) or len(payload) != info.size_bytes:
        raise OutputConflictError(f"{path} changed while it was being read")
    digest = sha256_bytes(payload)
    parquet = pq.ParquetFile(pa.BufferReader(payload))
    validate_chunk_schema(parquet.schema_arrow, info.name)
    # The full schema is validated above; only the legacy columns are materialized (sanitized_data would
    # otherwise double the memory of payload-heavy chunks).
    table = parquet.read(columns=list(OUTER_COLUMNS))
    del payload
    if table.num_rows != parquet.metadata.num_rows:
        raise ConverterError(f"{info.name}: read {table.num_rows} rows, metadata declares {parquet.metadata.num_rows}")
    normalized = normalize_chunk(table, info.name)
    del table
    bucket_ids = pa.array([bucket_of(pid, buckets) for pid in normalized.column("participant_id").to_pylist()],
                          pa.int64())
    counts: dict[str, int] = {}
    stem = info.name.removesuffix(".parquet")
    for bucket in sorted(set(bucket_ids.to_pylist())):
        part = normalized.filter(pc.equal(bucket_ids, bucket))
        directory = workspace.bucket_dir(int(bucket))
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"{stem}.parquet"
        temporary = new_temporary_file(directory, prefix=f".{stem}.")
        try:
            pq.write_table(part, temporary, compression="zstd")
            temporary.replace(destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        counts[f"{int(bucket):04d}"] = part.num_rows
    if sum(counts.values()) != normalized.num_rows:  # pragma: no cover - defensive
        raise ConverterError(f"{info.name}: bucket counts do not add up")
    record = {
        "chunk": info.name, "size_bytes": info.size_bytes, "mtime_ns": info.mtime_ns, "sha256": digest,
        "rows": normalized.num_rows, "bucket_rows": counts, "converter_version": CONVERTER_VERSION,
        "columns_written": list(OUTER_COLUMNS),
    }
    atomic_write_json(marker, record)
    return record
