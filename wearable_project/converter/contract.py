"""
Wearable Data Processing and Modeling project
Legacy export format contract for the chunk converter.
The native processors consume a cumulative export laid out as ``<participant_id>/<YYYY-M>.csv`` plus an empty
``export-ended.txt`` per participant. The phone-health database is now also delivered as a dump of Parquet
chunks. This module defines, in one place, every rule needed to rewrite one dump row as one legacy CSV row.
Every rule below was derived from, and is checked against, the last legacy export (``exported-at-2024-12``):

* Columns and order: the nine outer columns in ``OUTER_COLUMNS``; UTF-8 without BOM; CRLF line endings;
  minimal CSV quoting with doubled quote characters (Python's ``csv`` "excel" dialect).
* ``datetime``, ``created_at``, ``updated_at``: UTC wall clock, floored (not rounded) to whole seconds,
  written as ``YYYY-MM-DD HH:MM:SS`` with no zone suffix.
* ``data``: the JSON payload is decoded and rendered as ``repr(payload)`` (a list or an object) or ``str(payload)``
  (a bare integer: Google Fitness collecting-method-1 step counts). The rendered text is wrapped in double quotes if
  and only if it contains a comma, and embedded quotes are never escaped. A census of all 26,832,688 ``data`` cells
  of the legacy export found no exception: every comma-containing cell is quoted (25,865,261), every other cell is
  bare (967,423 integers and 4 ``[None]``). Any other top-level type is rejected because the legacy export provides
  no evidence of how it was written.
* File grouping: one file per participant and calendar month of the UTC ``datetime``, named ``{year}-{month}.csv``
  without zero padding (``2015-5.csv``, ``2021-11.csv``).
* Row order inside a file: ``data_source`` and ``name`` compared case-insensitively (the database collation),
  then the full-precision ``datetime``, then ``id`` (the order of a database ``ORDER BY``; checked on 105,565 files).
* ``participant_id`` and ``id`` are written as plain base-10 integers; ``collecting_method_version`` verbatim.
* Payload objects with duplicate keys are rejected (the source column is ``jsonb``, which cannot hold them; the
  2026-10 dump has none), as are non-finite numbers.

Converter versions: 1 quoted every list/object payload, sorted rows by the floored ``datetime`` text and accepted
duplicate payload keys; 2 quotes only comma-containing renderings (the legacy rule), sorts by the full-precision
``datetime`` and rejects duplicate keys. For the 2026-10 dump the two differ only in the 4 comma-free ``[None]``
payloads (3 month files of 2 participants): no two rows of the same participant, source and feature fall in the
same second with different sub-second times, and no payload has duplicate keys.
"""


from __future__ import annotations
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


CONVERTER_VERSION = "chunks-to-legacy-monthly-csv-2"
DEFAULT_BUCKETS = 512

OUTER_COLUMNS: tuple[str, ...] = (
    "id", "participant_id", "data_source", "name", "datetime", "data", "collecting_method_version",
    "created_at", "updated_at",
)
# Columns present in the dump that the legacy export never carried. They are read (to validate the schema) but
# intentionally not written: ``sanitized_data`` is a privacy-reduced copy of ``data``, ``uuid`` is a database row
# identifier, and ``research_stage`` is a constant placeholder (``n.s.``) in the dump.
DROPPED_DUMP_COLUMNS: tuple[str, ...] = ("sanitized_data", "uuid", "research_stage")
DUMP_COLUMNS: frozenset[str] = frozenset(OUTER_COLUMNS) | frozenset(DROPPED_DUMP_COLUMNS)

INTEGER_COLUMNS: frozenset[str] = frozenset({"id", "participant_id"})
TIMESTAMP_COLUMNS: frozenset[str] = frozenset({"datetime", "created_at", "updated_at"})
STRING_COLUMNS: frozenset[str] = frozenset({"data_source", "name", "data", "collecting_method_version"}) | frozenset(
    DROPPED_DUMP_COLUMNS
)

EXPORT_MARKER = "export-ended.txt"
CSV_ENCODING = "utf-8"
CSV_LINE_TERMINATOR = "\r\n"
HEADER_BYTES = (",".join(OUTER_COLUMNS) + CSV_LINE_TERMINATOR).encode(CSV_ENCODING)

TIMESTAMP_TEXT_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
MONTH_FILE_RE = re.compile(r"^(?P<year>\d{4})-(?P<month>[1-9]|1[0-2])\.csv$")


class ConverterError(Exception):
    """Base error for the chunk converter. Every converter failure is explicit; nothing is skipped silently."""


class ChunkSchemaError(ConverterError):
    """A dump chunk does not have the expected columns or column types."""


class PayloadEncodingError(ConverterError):
    """A payload cannot be represented with the legacy ``data`` encoding."""


class DuplicateConflictError(ConverterError):
    """Two dump rows share a source id but cannot be reconciled deterministically."""


class OutputConflictError(ConverterError):
    """The output directory holds content this conversion did not create, or the source changed underneath it."""


class VerificationError(ConverterError):
    """The written output does not reproduce the source rows exactly."""


def _reject_constant(value: str) -> Any:
    raise PayloadEncodingError(f"non-finite JSON constant {value!r} has no legacy representation")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise PayloadEncodingError(f"JSON number {value!r} overflows to a non-finite float")
    return number


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        keys = [key for key, _ in pairs]
        duplicated = sorted({key for key in keys if keys.count(key) > 1})
        raise PayloadEncodingError(f"JSON object has duplicate keys {duplicated[:5]}")
    return result


def decode_dump_payload(text: str) -> Any:
    """Decode one dump payload with the same number semantics the legacy exporter had (JSON floats as ``float``)."""

    if not isinstance(text, str):
        raise PayloadEncodingError(f"payload must be text, got {type(text).__name__}")
    return json.loads(text, parse_float=_finite_float, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)


def encode_payload(text: str) -> str:
    """Rewrite one dump payload (JSON text) as the legacy ``data`` cell text."""

    payload = decode_dump_payload(text)
    if isinstance(payload, (list, dict)):
        rendered = repr(payload)
    elif isinstance(payload, int) and not isinstance(payload, bool):
        rendered = str(payload)
    else:
        raise PayloadEncodingError(
            f"top-level payload type {type(payload).__name__} has no legacy encoding evidence"
        )
    return '"' + rendered + '"' if "," in rendered else rendered


def format_timestamp(value: datetime) -> str:
    """UTC wall clock floored to the second, ``YYYY-MM-DD HH:MM:SS``. Naive values are rejected."""

    if value.tzinfo is None or value.utcoffset() is None:
        raise ConverterError(f"timestamp {value!r} is not timezone-aware")
    utc = value.astimezone(timezone.utc).replace(microsecond=0, tzinfo=None)
    text = utc.strftime("%Y-%m-%d %H:%M:%S")
    if not TIMESTAMP_TEXT_RE.match(text):
        raise ConverterError(f"timestamp {value!r} cannot be written in the legacy format (got {text!r})")
    return text


def month_filename(value: datetime) -> str:
    """Legacy monthly file for a row: calendar month of its UTC ``datetime``, without zero padding."""

    if value.tzinfo is None or value.utcoffset() is None:
        raise ConverterError(f"timestamp {value!r} is not timezone-aware")
    utc = value.astimezone(timezone.utc)
    return f"{utc.year:04d}-{utc.month}.csv"


def row_sort_key(data_source: str, name: str, datetime_utc: datetime, row_id: int) -> tuple[Any, ...]:
    """
    Legacy row order. Case-insensitive source and feature name first (the original export was ordered by the
    database collation, which places ``BasalEnergyBurned`` before ``BMI``); the case-sensitive values follow only
    as a deterministic tie-breaker, then the full-precision ``datetime`` (as a database ``ORDER BY`` would compare
    it, so rows within the same second keep their true order) and finally ``id``.
    """

    if datetime_utc.tzinfo is None or datetime_utc.utcoffset() is None:
        raise ConverterError(f"timestamp {datetime_utc!r} is not timezone-aware")
    return (data_source.casefold(), name.casefold(), data_source, name, datetime_utc, int(row_id))


@dataclass(frozen=True, slots=True)
class LegacyRow:
    """One fully formatted legacy CSV row plus the keys needed to place it."""

    row_id: int
    participant_id: int
    data_source: str
    name: str
    datetime_utc: datetime
    datetime_text: str
    data_text: str
    collecting_method_version: str
    created_at_text: str
    updated_at_text: str
    month_file: str

    def sort_key(self) -> tuple[Any, ...]:
        return row_sort_key(self.data_source, self.name, self.datetime_utc, self.row_id)

    def cells(self) -> tuple[str, ...]:
        return (
            str(self.row_id), str(self.participant_id), self.data_source, self.name, self.datetime_text,
            self.data_text, self.collecting_method_version, self.created_at_text, self.updated_at_text,
        )


def build_legacy_row(
    *, row_id: int, participant_id: int, data_source: str, name: str, datetime_value: datetime, data: str,
    collecting_method_version: str, created_at: datetime, updated_at: datetime,
) -> LegacyRow:
    """Format one dump row. All validation that does not need other rows happens here."""

    if isinstance(row_id, bool) or not isinstance(row_id, int) or row_id <= 0:
        raise ConverterError(f"invalid source row id {row_id!r}")
    if isinstance(participant_id, bool) or not isinstance(participant_id, int) or participant_id <= 0:
        raise ConverterError(f"row {row_id}: invalid participant_id {participant_id!r}")
    for label, value in (("data_source", data_source), ("name", name),
                         ("collecting_method_version", collecting_method_version)):
        if not isinstance(value, str) or not value or value != value.strip():
            raise ConverterError(f"row {row_id}: invalid {label} {value!r}")
        if any(ch in value for ch in ("\r", "\n", "\x00")):
            raise ConverterError(f"row {row_id}: {label} contains a line break or NUL")
    try:
        data_text = encode_payload(data)
    except PayloadEncodingError as exc:
        raise PayloadEncodingError(f"row {row_id} ({data_source}/{name}): {exc}") from exc
    except ValueError as exc:  # json.JSONDecodeError
        raise PayloadEncodingError(f"row {row_id} ({data_source}/{name}): invalid JSON payload: {exc}") from exc
    return LegacyRow(
        row_id=row_id, participant_id=participant_id, data_source=data_source, name=name,
        datetime_utc=datetime_value.astimezone(timezone.utc), datetime_text=format_timestamp(datetime_value),
        data_text=data_text,
        collecting_method_version=collecting_method_version,
        created_at_text=format_timestamp(created_at), updated_at_text=format_timestamp(updated_at),
        month_file=month_filename(datetime_value),
    )
