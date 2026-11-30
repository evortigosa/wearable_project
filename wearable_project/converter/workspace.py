"""
Wearable Data Processing and Modeling project
Input inventory, output guards and the resumable work area of the chunk converter. Layout of an output root:

    <output>/
        <participant_id>/<YYYY-M>.csv ... export-ended.txt     published legacy export
        .converter/                                            hidden: ignored by the native processors
            run.json            run identity (input, inventory, settings); resuming requires an exact match
            partition/          per-bucket shuffle files and one completion marker per source chunk
            dedup.parquet       every duplicated source id with the kept and dropped dump rows
            plan.parquet        expected rows per participant after de-duplication
            stage/  trash/      transient participant directories used for atomic publication
            records/<pid>.json  published files, sizes, SHA-256 and row counts per participant
            buckets/<b>.json    bucket completion markers
            manifest.json       written last, after every check passed
"""


from __future__ import annotations
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import pyarrow as pa
from wearable_project import __version__
from wearable_project.converter._fs import atomic_write_json, read_json
from wearable_project.converter.contract import (
    CONVERTER_VERSION, DUMP_COLUMNS, INTEGER_COLUMNS, STRING_COLUMNS, TIMESTAMP_COLUMNS,
    ChunkSchemaError, ConverterError, OutputConflictError,
)


CHUNK_NAME_RE = re.compile(r"^chunk_\d{6}\.parquet$")
WORK_DIRNAME = ".converter"
# Files whose presence marks a directory as a managed native/curated product root: never write into one.
PRODUCT_STATE_FILES = (".wearable_state.sqlite", ".wearable_curation_state.sqlite", ".curation_contract.json")


@dataclass(frozen=True, slots=True)
class ChunkInfo:
    name: str
    size_bytes: int
    mtime_ns: int


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def inventory_chunks(input_dir: Path) -> list[ChunkInfo]:
    """List the dump chunks. Anything that is not a regular ``chunk_NNNNNN.parquet`` file is an error."""

    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise ConverterError(f"input is not a directory: {input_dir}")
    chunks: list[ChunkInfo] = []
    unexpected: list[str] = []
    for entry in sorted(os.scandir(input_dir), key=lambda item: item.name):
        if CHUNK_NAME_RE.match(entry.name) and entry.is_file(follow_symlinks=False):
            stat = entry.stat(follow_symlinks=False)
            chunks.append(ChunkInfo(entry.name, stat.st_size, stat.st_mtime_ns))
        else:
            unexpected.append(entry.name)
    if unexpected:
        raise ConverterError(
            f"input {input_dir} contains entries that are not dump chunks: {unexpected[:20]}"
            + (" ..." if len(unexpected) > 20 else "")
        )
    if not chunks:
        raise ConverterError(f"input {input_dir} contains no chunk_*.parquet files")
    return chunks


def validate_chunk_schema(schema: pa.Schema, chunk_name: str) -> None:
    names = list(schema.names)
    if len(names) != len(set(names)):
        raise ChunkSchemaError(f"{chunk_name}: duplicated column names {names}")
    missing = sorted(DUMP_COLUMNS - set(names))
    extra = sorted(set(names) - DUMP_COLUMNS)
    if missing or extra:
        raise ChunkSchemaError(f"{chunk_name}: missing columns {missing}, unexpected columns {extra}")
    for field in schema:
        kind = field.type
        if field.name in INTEGER_COLUMNS:
            ok = pa.types.is_integer(kind)
        elif field.name in TIMESTAMP_COLUMNS:
            ok = (pa.types.is_timestamp(kind) and kind.unit in {"s", "ms", "us"}
                  and kind.tz in {"UTC", "utc", "+00:00", "Etc/UTC"})
        elif field.name in STRING_COLUMNS:
            if pa.types.is_dictionary(kind):  # dictionary-encoded text casts exactly to plain text
                kind = kind.value_type
            ok = pa.types.is_string(kind) or pa.types.is_large_string(kind)
        else:  # pragma: no cover - guarded by the column-set check above
            ok = False
        if not ok:
            raise ChunkSchemaError(f"{chunk_name}: column {field.name!r} has unsupported type {field.type}")


def _is_within(path: Path, other: Path) -> bool:
    try:
        path.relative_to(other)
        return True
    except ValueError:
        return False


class Workspace:
    """Paths and run identity for one output root."""

    def __init__(self, output_dir: Path):
        self.output = Path(output_dir).absolute()
        self.root = self.output / WORK_DIRNAME
        self.run_file = self.root / "run.json"
        self.partition = self.root / "partition"
        self.partition_done = self.partition / "_done"
        self.dedup_file = self.root / "dedup.parquet"
        self.plan_file = self.root / "plan.parquet"
        self.stage = self.root / "stage"
        self.trash = self.root / "trash"
        self.records = self.root / "records"
        self.buckets = self.root / "buckets"
        self.manifest = self.root / "manifest.json"
        self.verification = self.root / "verification.json"

    def bucket_dir(self, bucket: int) -> Path:
        return self.partition / f"b{bucket:04d}"

    def record_path(self, participant_id: int) -> Path:
        return self.records / f"{participant_id}.json"

    def ensure_dirs(self) -> None:
        for path in (self.root, self.partition, self.partition_done, self.stage, self.trash, self.records,
                     self.buckets):
            path.mkdir(parents=True, exist_ok=True)


class WorkspaceLock:
    """
    Exclusive lock for one output root. ``O_CREAT | O_EXCL`` is used instead of ``flock`` because advisory locks
    are unreliable on NFS. A lock left by a killed process must be removed by hand after checking that no
    conversion is running; the file names the host and process that created it.
    """

    def __init__(self, workspace: "Workspace"):
        self.path = workspace.root / "lock"

    def __enter__(self) -> "WorkspaceLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            holder = self.path.read_text(encoding="utf-8", errors="replace").strip()
            raise OutputConflictError(
                f"{self.path} exists (held by {holder or 'unknown'}). Another conversion or verification may be "
                "running on this output; if none is, remove the lock file and retry."
            ) from None
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(f"host={os.uname().nodename} pid={os.getpid()} started={now_utc()}\n")
        return self

    def __exit__(self, *exc: Any) -> None:
        self.path.unlink(missing_ok=True)


def run_identity(input_dir: Path, chunks: list[ChunkInfo], buckets: int) -> dict[str, Any]:
    return {
        "converter_version": CONVERTER_VERSION,
        "input_dir": str(Path(input_dir).absolute()),
        "buckets": int(buckets),
        "chunks": [asdict(item) for item in chunks],
    }


def open_workspace(input_dir: Path, output_dir: Path, chunks: list[ChunkInfo], buckets: int) -> tuple[Workspace, bool]:
    """
    Create a new output root or reopen one this converter started with the same input and settings.
    Returns ``(workspace, resumed)``. Any other existing content is refused rather than overwritten.
    """

    input_dir = Path(input_dir).absolute()
    output_dir = Path(output_dir).absolute()
    real_input, real_output = input_dir.resolve(), output_dir.resolve()  # symlinks must not hide nesting
    if _is_within(real_output, real_input) or _is_within(real_input, real_output):
        raise OutputConflictError(f"input {input_dir} and output {output_dir} must not be nested")
    for marker in PRODUCT_STATE_FILES:
        if (output_dir / marker).exists():
            raise OutputConflictError(f"{output_dir} is a managed product root ({marker} present); refusing to write")
    workspace = Workspace(output_dir)
    identity = run_identity(input_dir, chunks, buckets)
    if output_dir.exists() and not output_dir.is_dir():
        raise OutputConflictError(f"output {output_dir} exists and is not a directory")
    if output_dir.is_dir() and any(output_dir.iterdir()):
        if not workspace.run_file.is_file():
            raise OutputConflictError(
                f"output {output_dir} is not empty and was not created by this converter; refusing to write"
            )
        stored = read_json(workspace.run_file)
        if stored.get("identity") != identity:
            raise OutputConflictError(
                f"output {output_dir} belongs to a different conversion (input, chunk inventory, converter version "
                "or bucket count differ); use a new output directory"
            )
        if workspace.manifest.is_file():
            raise OutputConflictError(f"output {output_dir} is already a completed conversion")
        workspace.ensure_dirs()
        return workspace, True
    output_dir.mkdir(parents=True, exist_ok=True)
    workspace.ensure_dirs()
    atomic_write_json(workspace.run_file, {
        "identity": identity,
        "created_at": now_utc(),
        "package_version": __version__,
    })
    return workspace, False
