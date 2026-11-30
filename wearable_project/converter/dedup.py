"""
Wearable Data Processing and Modeling project
Pass 2 of the chunk converter: global reconciliation of duplicated source ids and the expected-output plan.
The database dump can contain the same source row (same ``id``) more than once when the row was updated while the
dump was being taken. The legacy export held exactly one version of each row. Reconciliation rule:

* every version of an id must belong to the same participant (otherwise: ``DuplicateConflictError``);
* the version with the latest ``updated_at`` is kept;
* if several versions share that latest ``updated_at`` they must be identical in every written field (same content
  fingerprint); they are then collapsed to one. Differing content at the same ``updated_at`` cannot be ordered and
  stops the conversion.

The decision is global (computed over all buckets) so it does not depend on how participants were bucketed.
"""


from __future__ import annotations
from pathlib import Path
from typing import Any
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from wearable_project.converter._fs import new_temporary_file
from wearable_project.converter.contract import ConverterError, DuplicateConflictError
from wearable_project.converter.partition import bucket_of
from wearable_project.converter.workspace import Workspace


LIGHT_COLUMNS = ["id", "participant_id", "updated_at", "_fp", "_chunk", "_row"]


def _shuffle_files(workspace: Workspace) -> list[str]:
    files = sorted(str(path) for path in workspace.partition.glob("b*/chunk_*.parquet"))
    if not files:
        raise ConverterError("no partition files found; run the partition pass first")
    return files


def reconcile(workspace: Workspace, buckets: int, expected_rows: int) -> dict[str, Any]:
    """Compute ``dedup.parquet`` and ``plan.parquet``. Returns a summary."""

    table = ds.dataset(_shuffle_files(workspace), format="parquet").to_table(columns=LIGHT_COLUMNS)
    if table.num_rows != expected_rows:
        raise ConverterError(
            f"partition files hold {table.num_rows:,} rows but the source chunks hold {expected_rows:,}"
        )
    frame = table.to_pandas()
    del table
    # Lineage keys must be unique: one shuffle row per (chunk, row).
    if frame.duplicated(["_chunk", "_row"]).any():
        raise ConverterError("partition files contain the same source row twice (stale shuffle files?)")
    duplicated = frame[frame["id"].duplicated(keep=False)].copy()
    dedup_rows: list[dict[str, Any]] = []
    for row_id, group in duplicated.groupby("id", sort=True):
        participants = sorted(group["participant_id"].unique().tolist())
        if len(participants) != 1:
            raise DuplicateConflictError(f"source id {row_id} appears under participants {participants}")
        latest = group["updated_at"].max()
        winners = group[group["updated_at"] == latest].sort_values(["_chunk", "_row"])
        if winners["_fp"].nunique() != 1:
            raise DuplicateConflictError(
                f"source id {row_id} has {len(winners)} different versions with the same updated_at {latest}"
            )
        kept = winners.iloc[0]
        for _, version in group.sort_values(["updated_at", "_chunk", "_row"]).iterrows():
            if version["_chunk"] == kept["_chunk"] and version["_row"] == kept["_row"]:
                continue
            dedup_rows.append({
                "id": int(row_id), "participant_id": int(participants[0]),
                "kept_chunk": kept["_chunk"], "kept_row": int(kept["_row"]), "kept_updated_at": kept["updated_at"],
                "dropped_chunk": version["_chunk"], "dropped_row": int(version["_row"]),
                "dropped_updated_at": version["updated_at"], "same_content": bool(version["_fp"] == kept["_fp"]),
                "bucket": bucket_of(participants[0], buckets),
            })
    dedup = pd.DataFrame(dedup_rows, columns=[
        "id", "participant_id", "kept_chunk", "kept_row", "kept_updated_at", "dropped_chunk", "dropped_row",
        "dropped_updated_at", "same_content", "bucket",
    ])
    unique_ids = frame["id"].nunique()
    if len(frame) - len(dedup) != unique_ids:  # pragma: no cover - defensive arithmetic check
        raise ConverterError("de-duplication arithmetic does not close")
    plan = (frame.drop_duplicates("id").groupby("participant_id").size().rename("rows").reset_index())
    plan["bucket"] = [bucket_of(pid, buckets) for pid in plan["participant_id"]]
    for frame_out, destination in ((dedup, workspace.dedup_file), (plan, workspace.plan_file)):
        temporary = new_temporary_file(destination.parent, prefix=f".{destination.name}.")
        try:
            pq.write_table(pa.Table.from_pandas(frame_out, preserve_index=False), temporary)
            temporary.replace(destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    return {
        "source_rows": int(len(frame)), "unique_ids": int(unique_ids), "duplicated_ids": int(duplicated["id"].nunique()),
        "dropped_versions": int(len(dedup)), "dropped_identical_versions": int(dedup["same_content"].sum()),
        "participants": int(len(plan)),
    }
