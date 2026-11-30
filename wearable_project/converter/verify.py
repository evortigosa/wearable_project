"""
Wearable Data Processing and Modeling project
Independent end-to-end verification of a chunk conversion.
The verifier deliberately does not reuse the writer's code paths:

* expected rows are recomputed from the ORIGINAL dump chunks (not from the converter's partition files), with
  timestamps floored by pandas and payloads decoded with the standard ``json`` module;
* written rows are re-read from the published CSVs with Python's ``csv`` module and payload cells are decoded with
  ``ast.literal_eval`` (the inverse of the legacy ``repr`` encoding);
* duplicated ids are reconciled with an independent implementation of the rule (latest ``updated_at`` wins, ties
  must be identical), and a global pass checks that no id belongs to two participants.

Payloads are compared as order-preserving JSON text, so a changed value, type (``1`` vs ``1.0`` vs ``True``), key
order or nesting is detected; decoded cells may only contain JSON types (no tuples, sets or non-string keys), and the
legacy quoting rule is enforced (a payload cell is quoted if and only if its text contains a comma).
For every participant the mapping ``id -> (month file, row fingerprint)`` must match exactly, and every month file must
list its ids in exactly the expected order. Every file is also checked at byte level (header, UTF-8, CRLF only, no
BOM), every participant directory must hold exactly its month files plus an empty ``export-ended.txt``, and each
file's SHA-256 must match the publication record written by the converter.
"""


from __future__ import annotations
import ast
import csv
import hashlib
import io
import json
import multiprocessing as mp
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
from wearable_project.converter._fs import (
    atomic_write_json, new_temporary_file, raise_csv_field_limit, read_json, remove_tree,
)
from wearable_project.converter.contract import EXPORT_MARKER, VerificationError
from wearable_project.converter.workspace import WORK_DIRNAME, Workspace, WorkspaceLock, inventory_chunks


VERIFY_BUCKETS = 251  # deliberately different from (and coprime with) the converter's bucket count
HEADER = b"id,participant_id,data_source,name,datetime,data,collecting_method_version,created_at,updated_at\r\n"
MONTH_RE = re.compile(r"^(\d{4})-([1-9]|1[0-2])\.csv$")
INT_RE = re.compile(r"^-?\d+$")
STAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
JSON_SCALARS = (str, int, float, bool, type(None))


def _fingerprint(fields: list[str]) -> str:
    digest = hashlib.sha256()
    for text in fields:
        raw = text.encode("utf-8", "surrogatepass")
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)
    return digest.hexdigest()


def _canonical(value: Any) -> str:
    """Order-preserving JSON text: key order, value types and nesting all affect the result."""

    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _assert_json_types(value: Any) -> None:
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, inner in item.items():
                if not isinstance(key, str):
                    raise VerificationError(f"payload has a non-string key {key!r}")
                stack.append(inner)
        elif isinstance(item, list):
            stack.extend(item)
        elif not isinstance(item, JSON_SCALARS):
            raise VerificationError(f"payload contains a non-JSON value of type {type(item).__name__}")


def _floor_text(series: pd.Series) -> pd.Series:
    return series.dt.tz_convert("UTC").dt.floor("s").dt.strftime("%Y-%m-%d %H:%M:%S")


def _write_part(root: Path, prefix: str, bucket: int, chunk_name: str, frame: pd.DataFrame) -> None:
    directory = root / f"{prefix}{bucket:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    temporary = new_temporary_file(directory, prefix=".tmp-")
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), temporary)
    temporary.replace(directory / chunk_name)


def expected_from_chunk(input_dir: str, verify_root: str, chunk_name: str, expected_sha: str | None) -> dict[str, Any]:
    path = Path(input_dir) / chunk_name
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha is not None and digest != expected_sha:
        raise VerificationError(f"{chunk_name}: SHA-256 differs from the one recorded during conversion")
    frame = pq.read_table(pa.BufferReader(payload), columns=[
        "id", "participant_id", "data_source", "name", "datetime", "data", "collecting_method_version",
        "created_at", "updated_at",
    ]).to_pandas()
    del payload
    if frame.empty:
        return {"chunk": chunk_name, "rows": 0}
    dt = frame["datetime"].dt.tz_convert("UTC")
    texts = {c: _floor_text(frame[c]) for c in ("datetime", "created_at", "updated_at")}
    month = dt.dt.year.astype(str) + "-" + dt.dt.month.astype(str) + ".csv"
    fps = []
    for i, pid, src, name, dtt, data, cmv, cr, up in zip(
        frame["id"], frame["participant_id"], frame["data_source"], frame["name"], texts["datetime"], frame["data"],
        frame["collecting_method_version"], texts["created_at"], texts["updated_at"],
    ):
        fps.append(_fingerprint([str(int(i)), str(int(pid)), src, name, dtt, _canonical(json.loads(data)), cmv, cr, up]))
    out = pd.DataFrame({
        "participant_id": frame["participant_id"].astype("int64"), "id": frame["id"].astype("int64"),
        "updated_us": frame["updated_at"].dt.tz_convert("UTC").dt.as_unit("us").astype("int64"),
        "dt_us": dt.dt.as_unit("us").astype("int64"),
        "data_source": frame["data_source"].astype(str), "name": frame["name"].astype(str),
        "fp": fps, "month": month.values,
    })
    root = Path(verify_root)
    for vbucket, part in out.groupby(out["participant_id"] % VERIFY_BUCKETS):
        _write_part(root, "v", int(vbucket), chunk_name, part)
    ids = out[["id", "participant_id"]]
    for ibucket, part in ids.groupby(ids["id"] % VERIFY_BUCKETS):
        _write_part(root, "i", int(ibucket), chunk_name, part)
    return {"chunk": chunk_name, "rows": int(len(out))}


def check_id_bucket(verify_root: str, ibucket: int) -> list[str]:
    """Global rule, independent of participant bucketing: every id belongs to exactly one participant."""

    directory = Path(verify_root) / f"i{ibucket:04d}"
    files = sorted(directory.glob("chunk_*.parquet")) if directory.is_dir() else []
    if not files:
        return []
    ids = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    owners = ids.groupby("id")["participant_id"].nunique()
    shared = owners[owners > 1]
    return [f"ids under several participants: {shared.index[:10].tolist()}"] if len(shared) else []


def _decode_cell(cell: str) -> Any:
    """Inverse of the legacy encoding, enforcing its quoting rule: quoted if and only if the text has a comma."""

    if len(cell) >= 2 and cell[0] == '"' and cell[-1] == '"':
        inner = cell[1:-1]
        if "," not in inner:
            raise VerificationError("quoted payload without a comma (legacy rule: quote if and only if a comma)")
        value = ast.literal_eval(inner)
        if not isinstance(value, (list, dict)):
            raise VerificationError(f"quoted payload decodes to {type(value).__name__}")
        _assert_json_types(value)
        return value
    if "," in cell:
        raise VerificationError("bare payload containing a comma (legacy rule: quote if and only if a comma)")
    if INT_RE.match(cell):
        return int(cell)
    value = ast.literal_eval(cell)
    if not isinstance(value, (list, dict)):
        raise VerificationError(f"bare payload decodes to {type(value).__name__}")
    _assert_json_types(value)
    return value


def read_participant(participant_dir: Path) -> tuple[dict[int, tuple[str, str]], dict[str, list[int]], list[str],
                                                     dict[str, str]]:
    """Return ``{id: (month_file, fingerprint)}``, ``{month_file: ids in file order}``, problems and file hashes."""

    raise_csv_field_limit()
    problems: list[str] = []
    found: dict[int, tuple[str, str]] = {}
    order: dict[str, list[int]] = {}
    hashes: dict[str, str] = {}
    names = sorted(entry.name for entry in os.scandir(participant_dir))
    if EXPORT_MARKER not in names:
        problems.append("missing export-ended.txt")
    elif not (participant_dir / EXPORT_MARKER).is_file() or (participant_dir / EXPORT_MARKER).stat().st_size != 0:
        problems.append("export-ended.txt is not an empty file")
    for name in names:
        if name == EXPORT_MARKER:
            continue
        match = MONTH_RE.match(name)
        if match is None or not (participant_dir / name).is_file() or (participant_dir / name).is_symlink():
            problems.append(f"unexpected entry {name!r}")
            continue
        raw = (participant_dir / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        if not raw.startswith(HEADER):
            problems.append(f"{name}: header differs")
            continue
        if raw.count(b"\n") != raw.count(b"\r\n") or raw.count(b"\r") != raw.count(b"\r\n"):
            problems.append(f"{name}: line endings are not exclusively CRLF")
        if not raw.endswith(b"\r\n"):
            problems.append(f"{name}: does not end with CRLF")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            problems.append(f"{name}: not UTF-8 ({exc})")
            continue
        rows = list(csv.reader(io.StringIO(text, newline="")))[1:]
        if not rows:
            problems.append(f"{name}: has no data rows")
        sequence: list[int] = []
        for row in rows:
            if len(row) != 9:
                problems.append(f"{name}: row with {len(row)} fields")
                continue
            rid, pid, src, feat, dtt, cell, cmv, cr, up = row
            if pid != participant_dir.name:
                problems.append(f"{name}: participant_id {pid} in folder {participant_dir.name}")
            if not (INT_RE.match(rid) and all(STAMP_RE.match(x) for x in (dtt, cr, up))):
                problems.append(f"{name}: malformed id or timestamp in row {rid}")
                continue
            if f"{int(dtt[:4])}-{int(dtt[5:7])}.csv" != name:
                problems.append(f"{name}: row {rid} has datetime {dtt}")
            try:
                payload = _canonical(_decode_cell(cell))
            except Exception as exc:  # noqa: BLE001 - every failure is reported
                problems.append(f"{name}: row {rid} payload cannot be decoded: {exc}")
                continue
            fp = _fingerprint([rid, pid, src, feat, dtt, payload, cmv, cr, up])
            if int(rid) in found:
                problems.append(f"id {rid} appears twice")
            found[int(rid)] = (name, fp)
            sequence.append(int(rid))
        order[name] = sequence
    return found, order, problems, hashes


def _expected_order(group: pd.DataFrame) -> dict[str, list[int]]:
    keyed = group.assign(_src=group["data_source"].str.casefold(), _feat=group["name"].str.casefold())
    keyed = keyed.sort_values(["_src", "_feat", "data_source", "name", "dt_us", "id"], kind="mergesort")
    return {month: part["id"].astype(int).tolist() for month, part in keyed.groupby("month", sort=True)}


def verify_bucket(output_dir: str, verify_root: str, vbucket: int) -> dict[str, Any]:
    directory = Path(verify_root) / f"v{vbucket:04d}"
    files = sorted(directory.glob("chunk_*.parquet")) if directory.is_dir() else []
    stats: Counter = Counter()
    problems: list[str] = []
    if not files:
        return {"vbucket": vbucket, "stats": dict(stats), "problems": problems, "participants": []}
    expected = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    stats["source_rows"] = len(expected)
    latest = expected.groupby("id")["updated_us"].transform("max")
    winners = expected[expected["updated_us"] == latest]
    conflicting = winners.groupby("id")["fp"].nunique()
    if (conflicting > 1).any():
        problems.append(f"ids with conflicting latest versions: {conflicting[conflicting > 1].index[:10].tolist()}")
    owners = expected.groupby("id")["participant_id"].nunique()
    if (owners > 1).any():
        problems.append(f"ids under several participants: {owners[owners > 1].index[:10].tolist()}")
    winners = winners.drop_duplicates("id")
    stats["expected_rows"] = len(winners)
    workspace = Workspace(Path(output_dir))
    for pid, group in winners.groupby("participant_id"):
        pid = int(pid)
        want = {int(i): (m, fp) for i, m, fp in zip(group["id"], group["month"], group["fp"])}
        participant_dir = Path(output_dir) / str(pid)
        if not participant_dir.is_dir() or participant_dir.is_symlink():
            problems.append(f"participant {pid}: directory missing")
            continue
        got, order, issues, hashes = read_participant(participant_dir)
        problems.extend(f"participant {pid}: {issue}" for issue in issues)
        stats["participants"] += 1
        stats["files"] += len(hashes)
        stats["rows_read"] += len(got)
        if got != want:
            missing = sorted(set(want) - set(got)); extra = sorted(set(got) - set(want))
            changed = sorted(i for i in set(want) & set(got) if want[i] != got[i])
            problems.append(
                f"participant {pid}: rows differ (missing {len(missing)} e.g. {missing[:5]}, extra {len(extra)} e.g. "
                f"{extra[:5]}, changed {len(changed)} e.g. {changed[:5]})"
            )
            stats["participants_with_row_differences"] += 1
        expected_order = _expected_order(group)
        if order != expected_order:
            months = sorted(m for m in set(order) | set(expected_order) if order.get(m) != expected_order.get(m))
            problems.append(f"participant {pid}: row order differs in {months[:5]}")
            stats["participants_with_order_differences"] += 1
        record_path = workspace.record_path(pid)
        if record_path.is_file():
            record = read_json(record_path)
            if {k: v["sha256"] for k, v in record["files"].items()} != hashes:
                problems.append(f"participant {pid}: file hashes differ from the publication record")
        else:
            problems.append(f"participant {pid}: publication record missing")
    return {"vbucket": vbucket, "stats": dict(stats), "problems": problems,
            "participants": sorted(int(p) for p in winners["participant_id"].unique())}


def verify(input_dir: Path, output_dir: Path, *, workers: int = 8, progress: bool = True,
           max_problems_reported: int = 200) -> dict[str, Any]:
    input_dir = Path(input_dir).absolute(); output_dir = Path(output_dir).absolute()
    workspace = Workspace(output_dir)
    manifest = read_json(workspace.manifest) if workspace.manifest.is_file() else None
    if manifest is None:
        raise VerificationError(f"{output_dir} has no conversion manifest; the conversion did not finish")
    chunk_sha = manifest["source"]["chunk_sha256"]
    chunks = [item.name for item in inventory_chunks(input_dir)]
    if sorted(chunks) != sorted(chunk_sha):
        raise VerificationError("the input chunk inventory differs from the one recorded in the manifest")
    with WorkspaceLock(workspace):
        return _verify_locked(input_dir, output_dir, workspace, manifest, chunks, chunk_sha, workers=workers,
                              progress=progress, max_problems_reported=max_problems_reported)


def _verify_locked(input_dir: Path, output_dir: Path, workspace: Workspace, manifest: dict[str, Any], chunks: list[str],
                   chunk_sha: dict[str, str], *, workers: int, progress: bool,
                   max_problems_reported: int) -> dict[str, Any]:
    verify_root = workspace.root / "verify_work"
    remove_tree(verify_root)
    verify_root.mkdir()
    context = mp.get_context("spawn")
    problems: list[str] = []
    try:
        with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=context) as pool:
            futures = [pool.submit(expected_from_chunk, str(input_dir), str(verify_root), name, chunk_sha[name])
                       for name in chunks]
            source_rows = 0
            for future in tqdm(as_completed(futures), total=len(futures), desc="Verify: reading source", disable=not progress):
                source_rows += future.result()["rows"]
            futures = [pool.submit(check_id_bucket, str(verify_root), b) for b in range(VERIFY_BUCKETS)]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Verify: id ownership", disable=not progress):
                problems.extend(future.result())
            futures = [pool.submit(verify_bucket, str(output_dir), str(verify_root), b) for b in range(VERIFY_BUCKETS)]
            results = []
            for future in tqdm(as_completed(futures), total=len(futures), desc="Verify: reading output", disable=not progress):
                results.append(future.result())
    finally:
        remove_tree(verify_root)
    stats: Counter = Counter()
    expected_participants: set[int] = set()
    for result in results:
        stats.update(result["stats"])
        problems.extend(result["problems"])
        expected_participants.update(result["participants"])
    present = {entry.name for entry in os.scandir(output_dir)} - {WORK_DIRNAME}
    extra_dirs = sorted(present - {str(p) for p in expected_participants})
    if extra_dirs:
        problems.append(f"output holds directories with no source rows: {extra_dirs[:20]}")
    if stats["source_rows"] != source_rows or source_rows != manifest["source"]["rows"]:
        problems.append(f"source row accounting differs ({stats['source_rows']} vs {source_rows} vs manifest)")
    if stats["expected_rows"] != manifest["output"]["rows"] or stats["rows_read"] != stats["expected_rows"]:
        problems.append(
            f"row accounting differs: expected {stats['expected_rows']}, read {stats['rows_read']}, "
            f"manifest {manifest['output']['rows']}"
        )
    if stats["participants"] != manifest["output"]["participants"] or stats["files"] != manifest["output"]["files"]:
        problems.append(
            f"participant/file accounting differs: verified {stats['participants']}/{stats['files']}, manifest "
            f"{manifest['output']['participants']}/{manifest['output']['files']}"
        )
    report = {
        "status": "PASS" if not problems else "FAIL",
        "source_rows": source_rows, "expected_rows": int(stats["expected_rows"]), "rows_read": int(stats["rows_read"]),
        "participants": int(stats["participants"]), "files": int(stats["files"]),
        "problems": problems[:max_problems_reported], "problem_count": len(problems),
    }
    atomic_write_json(workspace.verification, report)
    if problems:
        raise VerificationError(f"verification failed with {len(problems)} problems; first: {problems[:5]}")
    return report
