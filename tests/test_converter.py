"""
Wearable Data Processing and Modeling project
Tests for the phone-health dump -> legacy monthly export converter (synthetic data only).
"""


from __future__ import annotations
import ast
import csv
import io
import json
import os
import random
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from wearable_project.converter import contract as C  # noqa: E402
from wearable_project.converter.contract import (  # noqa: E402
    ChunkSchemaError, ConverterError, DuplicateConflictError, OutputConflictError, PayloadEncodingError,
    VerificationError,
)
from wearable_project.converter.pipeline import convert  # noqa: E402
from wearable_project.converter.reference import compare_with_reference  # noqa: E402
from wearable_project.converter.verify import verify  # noqa: E402

UTC = timezone.utc


# --------------------------------------------------------------------------------------------------------------
# Synthetic dump helpers
# --------------------------------------------------------------------------------------------------------------
DUMP_SCHEMA = pa.schema([
    ("id", pa.int32()),
    ("data_source", pa.string()),
    ("name", pa.string()),
    ("datetime", pa.timestamp("us", tz="UTC")),
    ("data", pa.string()),
    ("created_at", pa.timestamp("us", tz="UTC")),
    ("updated_at", pa.timestamp("us", tz="UTC")),
    ("participant_id", pa.int64()),
    ("collecting_method_version", pa.string()),
    ("sanitized_data", pa.string()),
    ("uuid", pa.string()),
    ("research_stage", pa.string()),
])


def row(i, pid, name, day, data, *, source="AppleHealthkit", cmv="2.0", created=None, updated=None):
    day = day if isinstance(day, datetime) else datetime.fromisoformat(day).replace(tzinfo=UTC)
    created = created or datetime(2024, 1, 22, 6, 37, 20, 512775, tzinfo=UTC)
    updated = updated or created
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    return {"id": i, "data_source": source, "name": name, "datetime": day, "data": text, "created_at": created,
            "updated_at": updated, "participant_id": pid, "collecting_method_version": cmv,
            "sanitized_data": text, "uuid": f"uuid-{i}", "research_stage": "n.s."}


def write_chunk(directory: Path, index: int, rows: list[dict], schema=DUMP_SCHEMA) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"chunk_{index:06d}.parquet"
    columns = {f.name: [r[f.name] for r in rows] for f in schema}
    pq.write_table(pa.table(columns, schema=schema), path)
    return path


HR = [{"id": "A1", "value": 66, "end_date": "2023-10-04T02:59:55.181+0300",
       "metadata": {"h_k_metadata_key_heart_rate_motion_context": 0}, "source_id": "com.apple.health.X",
       "start_date": "2023-10-04T02:59:55.181+0300", "source_name": "Someone's Apple Watch"}]
BASAL = [{"value": 46.29169534197351, "end_date": "2021-11-30T03:00:00.000+0200",
          "start_date": "2021-11-30T02:00:00.000+0200"},
         {"value": 60.51400000000001, "end_date": "2021-11-30T02:00:00.000+0200",
          "start_date": "2021-11-30T01:00:00.000+0200"}]
GOOGLE_CAL = [{"day": "יום ו׳‏", "calorie": 1877.58642578125, "end_date": "2024-08-09T23:59:59.999Z",
               "start_date": "2024-08-09T00:00:00.000Z"}]


def standard_dump(root: Path) -> Path:
    """Three participants spread over chunks, with duplicates, mixed sources, an empty chunk and odd payloads."""

    chunks = root / "chunks"
    t0 = datetime(2026, 10, 16, 13, 0, 0, tzinfo=UTC)
    write_chunk(chunks, 0, [
        row(10, 1000000001, "BasalEnergyBurned", "2021-11-29", BASAL),
        row(11, 1000000001, "BMI", "2021-11-05", [{"value": 24.1}]),
        row(12, 1000000001, "HeartRate", "2023-10-04", HR),
        row(30, 1000000003, "StepCount", "2022-01-01", 519, source="GoogleFitness", cmv="1.0"),
        # Superseded version of id 40 (older updated_at): must be dropped.
        row(40, 1000000002, "StepCount", "2024-12-31", [{"value": 1}], updated=t0),
    ])
    write_chunk(chunks, 1, [
        row(13, 1000000001, "BloodGlucose", "2021-11-01", {"value": 5.5, "note": 'he said "hi"'}),
        row(14, 1000000001, "ActivitySummary", "2021-11-30", [{"a": True, "b": None, "c": "back\\slash"}]),
        row(31, 1000000003, "Calories", "2024-08-09", GOOGLE_CAL, source="GoogleFitness"),
        row(32, 1000000003, "StepCount", "2022-01-01", [{"value": 3}], source="GoogleFitness"),
        row(9, 1000000003, "StepCount", "2022-01-01", [{"value": 2}], source="GoogleFitness"),
        # Latest version of id 40.
        row(40, 1000000002, "StepCount", "2024-12-31", [{"value": 2}], updated=t0 + timedelta(minutes=5)),
        # Identical duplicate of id 41 (same updated_at, same content): collapsed.
        row(41, 1000000002, "Sleep", "2025-02-01", [{"value": "INBED", "line": "a\nb\tc"}]),
    ])
    write_chunk(chunks, 2, [])
    write_chunk(chunks, 3, [
        row(41, 1000000002, "Sleep", "2025-02-01", [{"value": "INBED", "line": "a\nb\tc"}]),
        row(42, 1000000002, "Steps", datetime(2025, 3, 1, 21, 30, 15, 900000, tzinfo=UTC), [{"count": 7}],
            source="GoogleHealthConnect", cmv="1.0"),
        row(15, 1000000001, "StepCount", datetime(2021, 11, 30, 23, 59, 59, 999999, tzinfo=UTC), [{"value": 1}]),
    ])
    return chunks


def rerecord(out: Path) -> None:
    """Rewrite every publication record from the files on disk (what a defective converter would have recorded)."""

    from wearable_project.converter._fs import atomic_write_json, sha256_file

    for record_path in (out / ".converter" / "records").glob("*.json"):
        record = json.loads(record_path.read_text())
        folder = out / record_path.stem
        for name, meta in record["files"].items():
            if (folder / name).is_file():
                meta["sha256"] = sha256_file(folder / name)
                meta["size_bytes"] = (folder / name).stat().st_size
        atomic_write_json(record_path, record)


def read_rows(path: Path) -> list[list[str]]:
    return list(csv.reader(io.StringIO(path.read_bytes().decode("utf-8"), newline="")))


# --------------------------------------------------------------------------------------------------------------
# Contract: payload encoding
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("payload, expected", [
    # Legacy rule: the rendering is quoted if and only if it contains a comma (census of 26,832,688 legacy cells).
    ([{"value": 46.29169534197351}], "[{'value': 46.29169534197351}]"),
    ([{"value": 46.29169534197351, "end_date": "x"}], "\"[{'value': 46.29169534197351, 'end_date': 'x'}]\""),
    ({"value": 2566}, "{'value': 2566}"),
    ({"value": 2566, "day": "Mon"}, "\"{'value': 2566, 'day': 'Mon'}\""),
    ([None], "[None]"),  # the only comma-free payloads of the legacy export (Google Fitness Weight)
    ([], "[]"),
    ({}, "{}"),
    ([{"v": 60.51400000000001}], "[{'v': 60.51400000000001}]"),
    ([{"v": 1e-05}], "[{'v': 1e-05}]"),
    ([{"v": 1.0}], "[{'v': 1.0}]"),
    ([{"v": True, "w": False, "n": None}], "\"[{'v': True, 'w': False, 'n': None}]\""),
    ([{"s": "a,b"}], "\"[{'s': 'a,b'}]\""),  # a comma inside a string also triggers quoting
    ([{"s": "it's", "t": 1}], "\"[{'s': \"it's\", 't': 1}]\""),
    ([{"s": 'say "x"', "t": 1}], "\"[{'s': 'say \"x\"', 't': 1}]\""),
    ([{"s": 'say "x"'}], "[{'s': 'say \"x\"'}]"),
    ([{"s": "a\nb", "t": 1}], "\"[{'s': 'a\\nb', 't': 1}]\""),
    ([{"s": "back\\slash", "t": 1}], "\"[{'s': 'back\\\\slash', 't': 1}]\""),
    ([{"s": "rtl‏mark", "t": 1}], "\"[{'s': 'rtl\\u200fmark', 't': 1}]\""),
    ([{"s": "יום ו׳", "t": 1}], "\"[{'s': 'יום ו׳', 't': 1}]\""),
    ([{"s": '{"nested": 1}', "t": 1}], '"' + "[{'s': '{\"nested\": 1}', 't': 1}]" + '"'),
    (519, "519"),
    (0, "0"),
    (-3, "-3"),
    (12345678901234567890, "12345678901234567890"),
])
def test_encode_payload_known_forms(payload, expected):
    assert C.encode_payload(json.dumps(payload, ensure_ascii=False)) == expected


def test_encode_payload_preserves_key_order_and_float_text():
    text = '{"z": 1, "a": 2.50, "m": [1, 2.0, 3e2]}'
    assert C.encode_payload(text) == "\"{'z': 1, 'a': 2.5, 'm': [1, 2.0, 300.0]}\""


@pytest.mark.parametrize("text", ['"a string"', "1.5", "true", "null", "NaN", "[Infinity]", "[1e400]", "{bad json"])
def test_encode_payload_rejects_unsupported(text):
    with pytest.raises((PayloadEncodingError, ValueError)):
        C.encode_payload(text)


def _random_value(rng: random.Random, depth: int = 0):
    alphabet = "abc'\"\\\n\t\r\x00\x07‏ יוםé😀{}[]:, "
    kind = rng.randrange(8 if depth < 3 else 5)
    if kind == 0:
        return rng.randint(-10**20, 10**20)
    if kind == 1:
        return rng.choice([0.1, 1e-05, 60.51400000000001, -2.5e300, 1.0, rng.random() * 10**rng.randint(-8, 8)])
    if kind == 2:
        return "".join(rng.choice(alphabet) for _ in range(rng.randrange(12)))
    if kind == 3:
        return rng.choice([True, False, None])
    if kind == 4:
        return json.dumps({"inner": rng.random()})
    if kind in (5, 6):
        return {"".join(rng.choice(alphabet) for _ in range(rng.randrange(1, 6))): _random_value(rng, depth + 1)
                for _ in range(rng.randrange(4))}
    return [_random_value(rng, depth + 1) for _ in range(rng.randrange(4))]


def test_encode_payload_round_trips_through_literal_eval_fuzz():
    rng = random.Random(20261126)
    for _ in range(3000):
        value = rng.choice([[_random_value(rng)], {"k": _random_value(rng)}, [_random_value(rng) for _ in range(3)]])
        text = json.dumps(value, ensure_ascii=rng.random() < 0.5)
        cell = C.encode_payload(text)
        rendered = repr(json.loads(text))
        if "," in rendered:
            assert cell == '"' + rendered + '"'
            assert ast.literal_eval(cell[1:-1]) == json.loads(text)
        else:
            assert cell == rendered
            assert ast.literal_eval(cell) == json.loads(text)


def test_encoded_payload_matches_production_decoders():
    from wearable_project.processing.apple_healthkit.parser import decode_payload as apple_decode
    from wearable_project.processing.google_fitness.parser import decode_payload as google_decode

    for payload in (BASAL, HR, GOOGLE_CAL, {"value": 2566}, [{"s": "it's \"q\" \\ \n"}], 519):
        text = json.dumps(payload, ensure_ascii=False)
        cell = C.encode_payload(text)
        # The legacy CSV cell (repr form) and the dump JSON decode to the same object with both production parsers.
        assert apple_decode(cell) == apple_decode(text) == json.loads(text)
        assert google_decode(cell) == google_decode(text) == json.loads(text)


# --------------------------------------------------------------------------------------------------------------
# Contract: timestamps, month files, ordering, row validation
# --------------------------------------------------------------------------------------------------------------
def test_format_timestamp_floors_and_converts_to_utc():
    assert C.format_timestamp(datetime(2024, 1, 22, 6, 37, 20, 999999, tzinfo=UTC)) == "2024-01-22 06:37:20"
    plus2 = timezone(timedelta(hours=2))
    assert C.format_timestamp(datetime(2021, 11, 30, 1, 0, 0, 500000, tzinfo=plus2)) == "2021-11-29 23:00:00"
    with pytest.raises(ConverterError):
        C.format_timestamp(datetime(2024, 1, 1))


def test_month_filename_uses_utc_month_without_padding():
    assert C.month_filename(datetime(2015, 5, 1, tzinfo=UTC)) == "2015-5.csv"
    assert C.month_filename(datetime(2021, 11, 30, 23, 59, 59, 999999, tzinfo=UTC)) == "2021-11.csv"
    minus2 = timezone(timedelta(hours=-2))
    assert C.month_filename(datetime(2021, 11, 30, 23, 0, tzinfo=minus2)) == "2021-12.csv"
    assert C.MONTH_FILE_RE.match("2015-5.csv") and not C.MONTH_FILE_RE.match("2015-05.csv")


def test_verifier_and_contract_agree_on_the_legacy_header():
    """The verifier defines the header independently; both definitions must stay identical."""

    from wearable_project.converter import verify as V

    assert V.HEADER == C.HEADER_BYTES == (
        b"id,participant_id,data_source,name,datetime,data,collecting_method_version,created_at,updated_at\r\n")


def test_row_order_matches_database_collation():
    d1 = datetime(2021, 11, 1, tzinfo=UTC); d30 = datetime(2021, 11, 30, tzinfo=UTC)
    keys = [
        C.row_sort_key("AppleHealthkit", "BMI", d1, 2),
        C.row_sort_key("GoogleFitness", "Calories", d1, 1),
        C.row_sort_key("AppleHealthkit", "BasalEnergyBurned", d30, 9),
        C.row_sort_key("AppleHealthkit", "BloodGlucose", d1, 1),
        C.row_sort_key("AppleHealthkit", "BMI", d1, 10),
    ]
    ordered = sorted(keys)
    # Observed in the legacy export: "... BasalEnergyBurned, BMI, BodyFatPercentage ..." and
    # "... ActiveEnergyBurned, BloodGlucose, BMI, DistanceWalkingRunning ...".
    assert [k[3] for k in ordered] == ["BasalEnergyBurned", "BloodGlucose", "BMI", "BMI", "Calories"]
    assert [k[-1] for k in ordered[2:4]] == [2, 10]  # numeric, not lexical, id order
    with pytest.raises(ConverterError):
        C.row_sort_key("AppleHealthkit", "BMI", datetime(2021, 11, 1), 1)


def test_rows_within_one_second_keep_full_precision_order(tmp_path):
    """Two rows in the same floored second: the database order is by full-precision datetime, not by id."""

    chunks = tmp_path / "chunks"
    base = datetime(2025, 3, 1, 21, 30, 15, tzinfo=UTC)
    write_chunk(chunks, 0, [
        row(50, 1000000001, "Steps", base.replace(microsecond=900000), [{"count": 2}], source="GoogleHealthConnect"),
        row(60, 1000000001, "Steps", base.replace(microsecond=100000), [{"count": 1}], source="GoogleHealthConnect"),
    ])
    out = tmp_path / "out"
    convert(chunks, out, workers=1, buckets=1, progress=False)
    rows = read_rows(out / "1000000001" / "2025-3.csv")[1:]
    assert [r[0] for r in rows] == ["60", "50"] and rows[0][4] == rows[1][4] == "2025-03-01 21:30:15"
    assert verify(chunks, out, workers=1, progress=False)["status"] == "PASS"


@pytest.mark.parametrize("text", ['{"a": 1, "a": 2}', '[{"x": {"k": 1, "k": 1}}]'])
def test_duplicate_payload_keys_are_rejected(text):
    with pytest.raises(PayloadEncodingError, match="duplicate keys"):
        C.encode_payload(text)


@pytest.mark.parametrize("field, value", [
    ("row_id", 0), ("row_id", True), ("participant_id", -1), ("name", " StepCount"), ("data_source", ""),
    ("collecting_method_version", "2.0\n"),
])
def test_build_legacy_row_rejects_invalid_fields(field, value):
    kwargs = dict(row_id=1, participant_id=1000000001, data_source="AppleHealthkit", name="StepCount",
                  datetime_value=datetime(2024, 1, 1, tzinfo=UTC), data="[]", collecting_method_version="2.0",
                  created_at=datetime(2024, 1, 1, tzinfo=UTC), updated_at=datetime(2024, 1, 1, tzinfo=UTC))
    kwargs[field] = value
    with pytest.raises(ConverterError):
        C.build_legacy_row(**kwargs)


# --------------------------------------------------------------------------------------------------------------
# End-to-end conversion
# --------------------------------------------------------------------------------------------------------------
def test_conversion_writes_exact_legacy_bytes(tmp_path):
    chunks = standard_dump(tmp_path)
    out = tmp_path / "exported-at-2026-10"
    manifest = convert(chunks, out, workers=1, buckets=3, progress=False)

    assert sorted(p.name for p in out.iterdir()) == [".converter", "1000000001", "1000000002", "1000000003"]
    p1 = out / "1000000001"
    assert sorted(p.name for p in p1.iterdir()) == ["2021-11.csv", "2023-10.csv", "export-ended.txt"]
    assert (p1 / "export-ended.txt").read_bytes() == b""

    def q(cell: str) -> str:  # CSV minimal quoting as written by the original export
        return '"' + cell.replace('"', '""') + '"'

    stamp = "2024-01-22 06:37:20"
    lines = [
        "id,participant_id,data_source,name,datetime,data,collecting_method_version,created_at,updated_at",
        # Case-insensitive name order (database collation): bloodglucose < bmi.
        f"14,1000000001,AppleHealthkit,ActivitySummary,2021-11-30 00:00:00,"
        + q("\"[{'a': True, 'b': None, 'c': 'back\\\\slash'}]\"") + f",2.0,{stamp},{stamp}",
        f"10,1000000001,AppleHealthkit,BasalEnergyBurned,2021-11-29 00:00:00,"
        + q("\"[{'value': 46.29169534197351, 'end_date': '2021-11-30T03:00:00.000+0200', "
            "'start_date': '2021-11-30T02:00:00.000+0200'}, {'value': 60.51400000000001, "
            "'end_date': '2021-11-30T02:00:00.000+0200', 'start_date': '2021-11-30T01:00:00.000+0200'}]\"")
        + f",2.0,{stamp},{stamp}",
        f"13,1000000001,AppleHealthkit,BloodGlucose,2021-11-01 00:00:00,"
        + q("\"{'value': 5.5, 'note': 'he said \"hi\"'}\"") + f",2.0,{stamp},{stamp}",
        f"11,1000000001,AppleHealthkit,BMI,2021-11-05 00:00:00,[{{'value': 24.1}}],2.0,{stamp},{stamp}",
        # Floored, not rounded: 23:59:59.999999 stays in November.
        f"15,1000000001,AppleHealthkit,StepCount,2021-11-30 23:59:59,[{{'value': 1}}],2.0,{stamp},{stamp}",
    ]
    assert (p1 / "2021-11.csv").read_bytes() == ("\r\n".join(lines) + "\r\n").encode("utf-8")

    # Duplicates: id 40 keeps the latest version, id 41 collapses to one row.
    p2_rows = [r for f in sorted((out / "1000000002").glob("*.csv")) for r in read_rows(f)[1:]]
    ids = [r[0] for r in p2_rows]
    assert ids.count("40") == 1 and ids.count("41") == 1
    assert next(r for r in p2_rows if r[0] == "40")[5] == "[{'value': 2}]"
    assert next(r for r in p2_rows if r[0] == "42")[4] == "2025-03-01 21:30:15"

    # Bare integer payload and Google ordering by datetime then numeric id.
    g = read_rows(out / "1000000003" / "2022-1.csv")[1:]
    assert [r[0] for r in g] == ["9", "30", "32"]
    assert g[1][5] == "519"

    assert manifest["reconciliation"]["dropped_versions"] == 2
    assert manifest["reconciliation"]["dropped_identical_versions"] == 1
    assert manifest["source"]["rows"] == 15  # 15 dump rows, ids 40 and 41 each present twice
    assert manifest["output"]["rows"] == 13
    assert not (out / ".converter" / "partition").exists()
    report = verify(chunks, out, workers=1, progress=False)
    assert report["status"] == "PASS" and report["rows_read"] == 13 and report["source_rows"] == 15


def test_conversion_is_deterministic_across_buckets_and_workers(tmp_path):
    chunks = standard_dump(tmp_path)
    a = tmp_path / "a"; b = tmp_path / "b"
    convert(chunks, a, workers=1, buckets=1, progress=False)
    convert(chunks, b, workers=2, buckets=7, progress=False)
    files_a = {p.relative_to(a): p.read_bytes() for p in a.rglob("*") if p.is_file() and ".converter" not in p.parts}
    files_b = {p.relative_to(b): p.read_bytes() for p in b.rglob("*") if p.is_file() and ".converter" not in p.parts}
    assert files_a == files_b and len(files_a) > 5


def test_output_is_accepted_by_production_parsers(tmp_path):
    from wearable_project.processing.apple_healthkit import parser as ap
    from wearable_project.processing.google_fitness import parser as gp

    chunks = standard_dump(tmp_path)
    out = tmp_path / "out"
    convert(chunks, out, workers=1, buckets=2, progress=False)
    for participant in ("1000000001", "1000000002", "1000000003"):
        for module in (ap, gp):
            sources = module.discover_month_files(out / participant)
            assert sources
            for source in sources:
                result = module.parse_month_file(source, participant)
                assert result.payload_decode_failures == 0
    # Same records as a handwritten legacy file with the original export's quoting.
    legacy = tmp_path / "legacy" / "1000000001"
    legacy.mkdir(parents=True)
    with (legacy / "2021-11.csv").open("w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\r\n")
        w.writerow(C.OUTER_COLUMNS)
        for r in read_rows(out / "1000000001" / "2021-11.csv")[1:]:
            w.writerow(r)
    src_new = ap.discover_month_files(out / "1000000001")[0]
    src_old = ap.discover_month_files(legacy)[0]
    assert src_new.sha256 == src_old.sha256


def test_multi_megabyte_payloads_convert_verify_and_compare(tmp_path):
    """Real payloads reach ~19 MB; the csv module's default 128 KiB field limit must not apply anywhere."""

    from wearable_project.processing.apple_healthkit import parser as ap

    big_list = [{"value": 60 + i % 40, "end_date": "2024-04-30T19:39:34.832+0300", "start_date":
                 "2024-04-30T19:39:34.832+0300", "source_name": "Watch"} for i in range(60000)]
    big_text = [{"note": "x'\"\\" * 750000}]
    chunks = tmp_path / "chunks"
    write_chunk(chunks, 0, [row(1, 1000000001, "HeartRate", "2024-04-30", big_list),
                            row(2, 1000000001, "Mindful", "2024-04-30", big_text)])
    out = tmp_path / "out"
    convert(chunks, out, workers=2, buckets=2, progress=False)
    month = out / "1000000001" / "2024-4.csv"
    assert month.stat().st_size > 6_000_000
    assert verify(chunks, out, workers=2, progress=False)["status"] == "PASS"
    report = compare_with_reference(out, out, workers=2, progress=False)
    assert report["files"] == {"reference_files": 1, "identical": 1, "rows_unchanged": 0,
                               "rows_same_updated_at_but_different": 0, "rows_deleted": 0, "rows_moved": 0,
                               "rows_updated": 0, "rows_added": 0}
    assert report["defects_suspected"] == 0
    result = ap.parse_month_file(ap.discover_month_files(out / "1000000001")[0], "1000000001")
    assert result.payload_decode_failures == 0 and result.payload_items_seen == 60001


def test_output_permissions_follow_umask(tmp_path):
    chunks = standard_dump(tmp_path)
    out = tmp_path / "out"
    previous = os.umask(0o022)
    try:
        convert(chunks, out, workers=1, buckets=2, progress=False)
    finally:
        os.umask(previous)
    for path in [out / "1000000001", *(out / "1000000001").iterdir()]:
        mode = stat.S_IMODE(path.stat().st_mode)
        assert mode == (0o755 if path.is_dir() else 0o644), (path, oct(mode))


# --------------------------------------------------------------------------------------------------------------
# Duplicates that cannot be reconciled
# --------------------------------------------------------------------------------------------------------------
def test_same_updated_at_with_different_content_is_rejected(tmp_path):
    chunks = tmp_path / "chunks"
    write_chunk(chunks, 0, [row(1, 1000000001, "StepCount", "2024-01-01", [{"value": 1}])])
    write_chunk(chunks, 1, [row(1, 1000000001, "StepCount", "2024-01-01", [{"value": 2}])])
    with pytest.raises(DuplicateConflictError):
        convert(chunks, tmp_path / "out", workers=1, buckets=2, progress=False)


def test_id_under_two_participants_is_rejected(tmp_path):
    # Different updated_at, so only the ownership rule (not the same-timestamp tie rule) can reject it.
    chunks = tmp_path / "chunks"
    t0 = datetime(2026, 10, 16, 13, 0, tzinfo=UTC)
    write_chunk(chunks, 0, [row(1, 1000000001, "StepCount", "2024-01-01", [{"value": 1}], updated=t0)])
    write_chunk(chunks, 1, [row(1, 1000000002, "StepCount", "2024-01-01", [{"value": 1}],
                                updated=t0 + timedelta(minutes=1))])
    with pytest.raises(DuplicateConflictError, match="appears under participants"):
        convert(chunks, tmp_path / "out", workers=1, buckets=2, progress=False)


# --------------------------------------------------------------------------------------------------------------
# Input and output guards
# --------------------------------------------------------------------------------------------------------------
def test_rejects_foreign_entries_in_input(tmp_path):
    chunks = standard_dump(tmp_path)
    (chunks / "notes.txt").write_text("x")
    with pytest.raises(ConverterError, match="not dump chunks"):
        convert(chunks, tmp_path / "out", workers=1, progress=False)


@pytest.mark.parametrize("mutate", ["missing", "extra", "type"])
def test_rejects_schema_drift(tmp_path, mutate):
    fields = list(DUMP_SCHEMA)
    rows = [row(1, 1000000001, "StepCount", "2024-01-01", [])]
    if mutate == "missing":
        fields = [f for f in fields if f.name != "uuid"]
    elif mutate == "extra":
        fields.append(pa.field("surprise", pa.string()))
        rows[0]["surprise"] = "x"
    else:
        fields = [pa.field("data", pa.int64()) if f.name == "data" else f for f in fields]
        rows[0]["data"] = 1
    write_chunk(tmp_path / "chunks", 0, rows, schema=pa.schema(fields))
    with pytest.raises(ChunkSchemaError):
        convert(tmp_path / "chunks", tmp_path / "out", workers=1, progress=False)


def test_accepts_dictionary_encoded_strings(tmp_path):
    fields = [pa.field(f.name, pa.dictionary(pa.int32(), pa.string())) if f.name in ("data_source", "name") else f
              for f in DUMP_SCHEMA]
    plain = tmp_path / "plain"; encoded = tmp_path / "encoded"
    rows = [row(1, 1000000001, "StepCount", "2024-01-01", [{"value": 1}]),
            row(2, 1000000001, "HeartRate", "2024-01-02", [{"value": 60}])]
    write_chunk(plain, 0, rows)
    write_chunk(encoded, 0, rows, schema=pa.schema(fields))
    assert pq.read_schema(encoded / "chunk_000000.parquet").field("name").type == pa.dictionary(pa.int32(), pa.string())
    convert(plain, tmp_path / "a", workers=1, buckets=1, progress=False)
    convert(encoded, tmp_path / "b", workers=1, buckets=1, progress=False)
    assert (tmp_path / "a" / "1000000001" / "2024-1.csv").read_bytes() == \
        (tmp_path / "b" / "1000000001" / "2024-1.csv").read_bytes()


def test_refuses_output_nested_in_input_through_a_symlink(tmp_path):
    chunks = standard_dump(tmp_path)
    link = tmp_path / "link"
    link.symlink_to(chunks, target_is_directory=True)
    # "link/out" resolves inside the input directory even though the literal path does not.
    with pytest.raises(OutputConflictError, match="nested"):
        convert(chunks, link / "out", workers=1, progress=False)


def test_rejects_nulls(tmp_path):
    r = row(1, 1000000001, "StepCount", "2024-01-01", [])
    r["collecting_method_version"] = None
    write_chunk(tmp_path / "chunks", 0, [r])
    with pytest.raises(ConverterError, match="null"):
        convert(tmp_path / "chunks", tmp_path / "out", workers=1, progress=False)


def test_rejects_unsupported_payload_type(tmp_path):
    write_chunk(tmp_path / "chunks", 0, [row(1, 1000000001, "StepCount", "2024-01-01", '"text"')])
    with pytest.raises(PayloadEncodingError):
        convert(tmp_path / "chunks", tmp_path / "out", workers=1, progress=False)


def test_refuses_foreign_or_product_output(tmp_path):
    chunks = standard_dump(tmp_path)
    foreign = tmp_path / "foreign"; foreign.mkdir(); (foreign / "x").write_text("x")
    with pytest.raises(OutputConflictError):
        convert(chunks, foreign, workers=1, progress=False)
    product = tmp_path / "product"; product.mkdir(); (product / ".wearable_state.sqlite").write_text("")
    with pytest.raises(OutputConflictError, match="managed product root"):
        convert(chunks, product, workers=1, progress=False)
    with pytest.raises(OutputConflictError):
        convert(chunks, chunks / "nested", workers=1, progress=False)


def test_refuses_completed_or_mismatched_output(tmp_path):
    chunks = standard_dump(tmp_path)
    out = tmp_path / "out"
    convert(chunks, out, workers=1, buckets=2, progress=False)
    with pytest.raises(OutputConflictError, match="already a completed"):
        convert(chunks, out, workers=1, buckets=2, progress=False)
    with pytest.raises(OutputConflictError, match="different conversion"):
        convert(chunks, out, workers=1, buckets=3, progress=False)


def test_concurrent_run_is_refused_and_lock_is_released(tmp_path):
    from wearable_project.converter.workspace import Workspace, WorkspaceLock, inventory_chunks, open_workspace

    chunks = standard_dump(tmp_path)
    out = tmp_path / "out"
    workspace, _ = open_workspace(chunks, out, inventory_chunks(chunks), 2)
    with WorkspaceLock(workspace):
        with pytest.raises(OutputConflictError, match="lock"):
            convert(chunks, out, workers=1, buckets=2, progress=False)
    assert not (out / ".converter" / "lock").exists()
    # A failing run releases its lock too.
    bad = tmp_path / "bad"
    write_chunk(bad, 0, [row(1, 1000000001, "StepCount", "2024-01-01", '"text"')])
    with pytest.raises(PayloadEncodingError):
        convert(bad, tmp_path / "bad-out", workers=1, progress=False)
    assert not Workspace(tmp_path / "bad-out").root.joinpath("lock").exists()
    convert(chunks, out, workers=1, buckets=2, progress=False)
    assert not (out / ".converter" / "lock").exists()


# --------------------------------------------------------------------------------------------------------------
# Resume after a crash
# --------------------------------------------------------------------------------------------------------------
def test_resume_after_crash_produces_identical_output(tmp_path, monkeypatch):
    from wearable_project.converter import assemble

    chunks = standard_dump(tmp_path)
    clean = tmp_path / "clean"
    convert(chunks, clean, workers=1, buckets=1, progress=False)

    crashed = tmp_path / "crashed"
    original = assemble.build_participant
    calls = {"n": 0}

    def flaky(stage_dir, rows):
        calls["n"] += 1
        if calls["n"] == 2:
            original(stage_dir, rows)  # files written into stage, then the "crash"
            raise RuntimeError("simulated crash")
        return original(stage_dir, rows)

    monkeypatch.setattr(assemble, "build_participant", flaky)
    with pytest.raises(RuntimeError, match="simulated crash"):
        convert(chunks, crashed, workers=1, buckets=1, progress=False)
    monkeypatch.setattr(assemble, "build_participant", original)
    # Exactly one participant was published before the crash; nothing half-written is visible.
    published = [p for p in crashed.iterdir() if p.name != ".converter"]
    assert len(published) == 1
    # Simulate a published directory without its record (crash between rename and record write).
    (crashed / ".converter" / "records" / f"{published[0].name}.json").unlink()
    convert(chunks, crashed, workers=1, buckets=1, progress=False)
    files = lambda root: {p.relative_to(root): p.read_bytes() for p in root.rglob("*")
                          if p.is_file() and ".converter" not in p.parts}
    assert files(crashed) == files(clean)
    assert not any((crashed / ".converter" / "stage").iterdir())
    assert not any((crashed / ".converter" / "trash").iterdir())
    assert verify(chunks, crashed, workers=1, progress=False)["status"] == "PASS"


def _published(root: Path) -> dict:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file() and ".converter" not in p.parts}


def _crash_on_call(monkeypatch, module, attribute: str, call: int) -> None:
    """Replace ``module.attribute`` so that its ``call``-th invocation raises before doing anything."""

    original = getattr(module, attribute)
    counter = {"n": 0}

    def wrapper(*args, **kwargs):
        counter["n"] += 1
        if counter["n"] == call:
            raise RuntimeError(f"simulated crash in {attribute}")
        return original(*args, **kwargs)

    monkeypatch.setattr(module, attribute, wrapper)


CRASH_POINTS = {
    # name: (module, attribute, call) -- every boundary of every pass
    "partition_marker": ("partition", "atomic_write_json", 2),       # chunk 2 shuffled but not marked done
    "partition_mid_chunk": ("partition", "new_temporary_file", 3),   # a chunk's bucket files partially written
    "reconcile_between_files": ("dedup", "new_temporary_file", 2),   # dedup.parquet written, plan.parquet not
    "assemble_before_publish": ("assemble", "publish", 2),           # second participant staged, not published
    "assemble_after_publish": ("assemble", "atomic_write_json", 2),  # published, record not written
    "between_buckets": ("pipeline", "assemble_bucket", 2),           # bucket 0 complete, others not started
    "rehash": ("pipeline", "_hash_chunk", 2),                        # final source re-hash interrupted
    "manifest": ("pipeline", "atomic_write_json", 1),                # partition retired, manifest not written
}


@pytest.mark.parametrize("point", sorted(CRASH_POINTS))
def test_crash_at_every_boundary_then_resume_is_byte_identical(tmp_path, monkeypatch, point):
    import importlib

    chunks = standard_dump(tmp_path)
    clean = tmp_path / "clean"
    convert(chunks, clean, workers=1, buckets=3, progress=False)

    module_name, attribute, call = CRASH_POINTS[point]
    module = importlib.import_module(f"wearable_project.converter.{module_name}")
    crashed = tmp_path / "crashed"
    _crash_on_call(monkeypatch, module, attribute, call)
    with pytest.raises(RuntimeError, match="simulated crash"):
        convert(chunks, crashed, workers=1, buckets=3, progress=False)
    monkeypatch.undo()
    assert not (crashed / ".converter" / "manifest.json").exists()
    assert not (crashed / ".converter" / "lock").exists()
    # Every participant directory visible after the crash is complete (published atomically).
    for folder in crashed.iterdir():
        if folder.name != ".converter":
            assert (folder / "export-ended.txt").is_file()
    manifest = convert(chunks, crashed, workers=1, buckets=3, progress=False)
    assert manifest["resumed"] is True
    assert _published(crashed) == _published(clean)
    for transient in ("stage", "trash"):
        assert not any((crashed / ".converter" / transient).iterdir())
    assert not (crashed / ".converter" / "partition").exists()
    assert verify(chunks, crashed, workers=1, progress=False)["status"] == "PASS"


@pytest.mark.parametrize("problem", ["stray_entry", "missing_participant"])
def test_final_check_rejects_an_output_root_changed_during_the_run(tmp_path, monkeypatch, problem):
    """Entries added to, or participant folders removed from, the output root before the final check are fatal."""

    import importlib
    from wearable_project.converter import pipeline

    chunks = standard_dump(tmp_path)
    out = tmp_path / "out"
    _crash_on_call(monkeypatch, pipeline, "_hash_chunk", 1)  # all buckets complete, crash before the final checks
    with pytest.raises(RuntimeError):
        convert(chunks, out, workers=1, buckets=2, progress=False)
    monkeypatch.undo()
    if problem == "stray_entry":
        (out / "notes.txt").write_text("x")
    else:
        import shutil
        shutil.rmtree(out / "1000000002")  # its bucket is marked complete, so the resume does not rebuild it
    with pytest.raises(ConverterError, match="output root mismatch"):
        convert(chunks, out, workers=1, buckets=2, progress=False)
    assert not (out / ".converter" / "manifest.json").exists()


def test_crash_after_manifest_leaves_a_complete_verifiable_export(tmp_path, monkeypatch):
    from wearable_project.converter import pipeline

    chunks = standard_dump(tmp_path)
    out = tmp_path / "out"
    original = pipeline.remove_tree

    def fail_on_retired(path):
        if "partition-" in str(path):
            raise RuntimeError("simulated crash while deleting retired shuffle files")
        return original(path)

    monkeypatch.setattr(pipeline, "remove_tree", fail_on_retired)
    with pytest.raises(RuntimeError, match="simulated crash"):
        convert(chunks, out, workers=1, buckets=2, progress=False)
    monkeypatch.undo()
    assert (out / ".converter" / "manifest.json").is_file()
    assert verify(chunks, out, workers=1, progress=False)["status"] == "PASS"


def test_resume_rebuilds_a_published_file_corrupted_with_the_same_size(tmp_path, monkeypatch):
    from wearable_project.converter import assemble

    chunks = standard_dump(tmp_path)
    clean = tmp_path / "clean"
    convert(chunks, clean, workers=1, buckets=1, progress=False)
    crashed = tmp_path / "crashed"
    _crash_on_call(monkeypatch, assemble, "publish", 3)  # participants 1 and 2 published, then crash
    with pytest.raises(RuntimeError):
        convert(chunks, crashed, workers=1, buckets=1, progress=False)
    monkeypatch.undo()
    target = crashed / "1000000001" / "2021-11.csv"
    raw = bytearray(target.read_bytes())
    position = raw.index(b"46.29169534197351") + 3
    raw[position] = ord("8") if raw[position] != ord("8") else ord("7")  # same size, different content
    target.write_bytes(bytes(raw))
    convert(chunks, crashed, workers=1, buckets=1, progress=False)
    assert _published(crashed) == _published(clean)
    assert verify(chunks, crashed, workers=1, progress=False)["status"] == "PASS"


def test_source_change_during_conversion_blocks_the_manifest(tmp_path, monkeypatch):
    """The final re-hash must catch a chunk that changed after it was partitioned."""

    from wearable_project.converter import pipeline

    chunks = standard_dump(tmp_path)
    out = tmp_path / "out"
    original = pipeline._hash_chunk

    def tampered(input_dir, chunk):
        name, digest, size, mtime = original(input_dir, chunk)
        return name, ("0" * 64 if name == "chunk_000001.parquet" else digest), size, mtime

    monkeypatch.setattr(pipeline, "_hash_chunk", tampered)
    with pytest.raises(OutputConflictError, match="chunk_000001.parquet changed"):
        convert(chunks, out, workers=1, buckets=2, progress=False)
    assert not (out / ".converter" / "manifest.json").exists()
    assert not (out / ".converter" / "lock").exists()


def test_source_change_between_runs_is_rejected(tmp_path):
    chunks = standard_dump(tmp_path)
    out = tmp_path / "out"
    from wearable_project.converter.workspace import inventory_chunks, open_workspace
    open_workspace(chunks, out, inventory_chunks(chunks), 2)  # an interrupted run left its identity behind
    os.utime(chunks / "chunk_000000.parquet", ns=(1, 1))
    with pytest.raises(OutputConflictError, match="different conversion"):
        convert(chunks, out, workers=1, buckets=2, progress=False)


# --------------------------------------------------------------------------------------------------------------
# Verification catches tampering
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("tamper", ["byte", "drop_row", "swap_rows", "extra_dir", "marker", "lf", "key_order",
                                    "nested_tuple", "top_tuple", "int_to_float", "swap_same_group",
                                    "stray_file", "zero_pad_id", "quote_without_comma", "unquote_with_comma",
                                    "lf_one_row"])
def test_verify_detects_tampering(tmp_path, tamper):
    chunks = standard_dump(tmp_path)
    out = tmp_path / "out"
    convert(chunks, out, workers=1, buckets=2, progress=False)
    target = out / "1000000001" / "2021-11.csv"
    raw = target.read_bytes()
    lines = raw.split(b"\r\n")
    google = out / "1000000003" / "2022-1.csv"
    def rewrite_cell(row_id: str, change) -> None:
        rows = read_rows(target)
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\r\n")
            for r in rows:
                if r[0] == row_id:
                    r[5] = change(r[5])
                writer.writerow(r)

    if tamper == "quote_without_comma":  # BMI payload has no comma, so it must stay bare
        rewrite_cell("11", lambda cell: '"' + cell + '"')
    elif tamper == "unquote_with_comma":  # ActivitySummary payload has commas, so it must be quoted
        rewrite_cell("14", lambda cell: cell[1:-1])
    elif tamper == "key_order":  # same content, different key order: repr preserves order, so this is a change
        old = b"'end_date': '2021-11-30T03:00:00.000+0200', 'start_date': '2021-11-30T02:00:00.000+0200'"
        new = b"'start_date': '2021-11-30T02:00:00.000+0200', 'end_date': '2021-11-30T03:00:00.000+0200'"
        assert raw.count(old) == 1
        target.write_bytes(raw.replace(old, new))
    elif tamper == "nested_tuple":  # follows the quoting rule (the tuple adds a comma), so only the type is wrong
        rewrite_cell("11", lambda cell: "\"[{'value': (24.1,)}]\"")
    elif tamper == "top_tuple":
        rewrite_cell("11", lambda cell: "\"({'value': 24.1},)\"")
    elif tamper == "int_to_float":
        g = google.read_bytes()
        assert g.count(b"[{'value': 3}]") == 1
        google.write_bytes(g.replace(b"[{'value': 3}]", b"[{'value': 3.0}]"))
    elif tamper == "swap_same_group":  # same source, feature and datetime: only the id order distinguishes them
        g = google.read_bytes().split(b"\r\n")
        google.write_bytes(b"\r\n".join([g[0], g[2], g[1]] + g[3:]))
    elif tamper == "stray_file":
        (out / "1000000001" / "notes.txt").write_text("x")
    elif tamper == "zero_pad_id":
        assert lines[2].startswith(b"10,")
        target.write_bytes(b"\r\n".join(lines[:2] + [b"0" + lines[2]] + lines[3:]))
    elif tamper == "byte":
        target.write_bytes(raw.replace(b"46.29169534197351", b"46.29169534197352"))
    elif tamper == "drop_row":
        target.write_bytes(b"\r\n".join(lines[:2] + lines[3:]))
    elif tamper == "swap_rows":
        target.write_bytes(b"\r\n".join([lines[0], lines[2], lines[1]] + lines[3:]))
    elif tamper == "extra_dir":
        (out / "1999999999").mkdir()
    elif tamper == "marker":
        (out / "1000000001" / "export-ended.txt").unlink()
    elif tamper == "lf":
        target.write_bytes(raw.replace(b"\r\n", b"\n"))
    elif tamper == "lf_one_row":  # header intact, one data row ends with a bare LF
        head, rest = raw.split(b"\r\n", 1)
        target.write_bytes(head + b"\r\n" + rest.replace(b"\r\n", b"\n", 1))
    # Simulate a defective converter that also recorded the defective bytes: the content checks, not the record
    # hashes, must catch the problem.
    rerecord(out)
    with pytest.raises(VerificationError):
        verify(chunks, out, workers=1, progress=False)
    problems = json.loads((out / ".converter" / "verification.json").read_text())["problems"]
    expected = {
        "byte": "rows differ", "drop_row": "rows differ", "swap_rows": "row order differs",
        "extra_dir": "no source rows", "marker": "missing export-ended.txt", "lf": "header differs",
        "key_order": "rows differ", "nested_tuple": "non-JSON value of type tuple",
        "top_tuple": "quoted payload decodes to tuple", "int_to_float": "rows differ",
        "swap_same_group": "row order differs", "stray_file": "unexpected entry", "zero_pad_id": "rows differ",
        "quote_without_comma": "legacy rule: quote if and only if a comma",
        "unquote_with_comma": "legacy rule: quote if and only if a comma",
        "lf_one_row": "line endings are not exclusively CRLF",
    }[tamper]
    assert any(expected in problem for problem in problems), problems
    assert not any("hashes differ from the publication record" in problem for problem in problems), problems


def test_verify_detects_files_modified_after_publication(tmp_path):
    """A published file changed later (record untouched) is caught by the record hashes even if it still decodes."""

    chunks = standard_dump(tmp_path)
    out = tmp_path / "out"
    convert(chunks, out, workers=1, buckets=2, progress=False)
    target = out / "1000000001" / "2021-11.csv"
    target.write_bytes(target.read_bytes().replace(b"2021-11-29 00:00:00", b"2021-11-28 00:00:00"))
    with pytest.raises(VerificationError):
        verify(chunks, out, workers=1, progress=False)
    problems = json.loads((out / ".converter" / "verification.json").read_text())["problems"]
    assert any("file hashes differ from the publication record" in problem for problem in problems), problems


def test_global_id_ownership_check(tmp_path):
    from wearable_project.converter.verify import check_id_bucket

    root = tmp_path / "verify_work" / "i0005"
    root.mkdir(parents=True)
    pq.write_table(pa.table({"id": [5, 256], "participant_id": [1000000001, 1000000001]}), root / "chunk_000000.parquet")
    assert check_id_bucket(str(tmp_path / "verify_work"), 5) == []
    pq.write_table(pa.table({"id": [5], "participant_id": [1000000002]}), root / "chunk_000001.parquet")
    problems = check_id_bucket(str(tmp_path / "verify_work"), 5)
    assert problems and "5" in problems[0]


# --------------------------------------------------------------------------------------------------------------
# Reference comparison
# --------------------------------------------------------------------------------------------------------------
def test_reference_comparison_classifies_months(tmp_path):
    first = tmp_path / "first"
    write_chunk(first, 0, [
        row(1, 1000000001, "StepCount", "2024-01-01", [{"value": 1}]),
        row(2, 1000000001, "StepCount", "2024-02-01", [{"value": 1}]),
        row(3, 1000000001, "StepCount", "2024-03-01", [{"value": 1}]),
        row(5, 1000000001, "StepCount", "2024-04-30", [{"value": 1}]),
        row(6, 1000000001, "StepCount", "2024-04-01", [{"value": 1}]),
    ])
    ref = tmp_path / "ref"
    convert(first, ref, workers=1, buckets=1, progress=False)
    later = datetime(2026, 1, 1, tzinfo=UTC)
    second = tmp_path / "second"
    write_chunk(second, 0, [
        row(1, 1000000001, "StepCount", "2024-01-01", [{"value": 1}]),                    # unchanged month
        row(2, 1000000001, "StepCount", "2024-02-01", [{"value": 9}], updated=later),      # updated in place
        row(4, 1000000001, "StepCount", "2025-01-01", [{"value": 1}]),                    # new month; id 3 deleted
        row(5, 1000000001, "StepCount", "2024-05-01", [{"value": 1}], updated=later),      # moved April -> May
        row(6, 1000000001, "StepCount", "2024-04-01", [{"value": 1}]),                    # April now differs
    ])
    new = tmp_path / "new"
    convert(second, new, workers=1, buckets=1, progress=False)
    report = compare_with_reference(ref, new, workers=1, progress=False)
    assert report["files"] == {
        "reference_files": 4, "identical": 1, "changed": 2, "missing_in_converted": 1,
        "new_months_in_converted": 2, "rows_unchanged": 1, "rows_same_updated_at_but_different": 0,
        "rows_deleted": 1, "rows_moved": 1, "rows_updated": 1, "rows_added": 1,
    }
    assert report["defects_suspected"] == 0
    assert report["participants_with_missing_months"] == {"1000000001": ["2024-3.csv"]}
    assert report["deleted_row_examples"] == [["1000000001", "3", "2024-3.csv"]]


def test_reference_comparison_flags_rows_changed_without_updated_at(tmp_path, capsys):
    """A row whose id and updated_at did not change must be identical, even inside a file that changed."""

    from wearable_project.cli import main

    first = tmp_path / "first"
    write_chunk(first, 0, [row(1, 1000000001, "StepCount", "2024-01-01", [{"value": 1}]),
                           row(2, 1000000001, "StepCount", "2024-01-02", [{"value": 2}])])
    ref = tmp_path / "ref"
    convert(first, ref, workers=1, buckets=1, progress=False)
    second = tmp_path / "second"
    write_chunk(second, 0, [
        row(1, 1000000001, "StepCount", "2024-01-01", [{"value": 1}]),
        row(2, 1000000001, "StepCount", "2024-01-02", [{"value": 9}], updated=datetime(2026, 1, 1, tzinfo=UTC)),
    ])
    new = tmp_path / "new"
    convert(second, new, workers=1, buckets=1, progress=False)
    clean = compare_with_reference(ref, new, workers=1, progress=False)
    assert clean["defects_suspected"] == 0
    assert clean["files"]["changed"] == 1 and clean["files"]["rows_unchanged"] == 1 and clean["files"]["rows_updated"] == 1
    # Simulate a converter defect on the unchanged row (id 1) inside the changed file.
    month = new / "1000000001" / "2024-1.csv"
    month.write_bytes(month.read_bytes().replace(b"[{'value': 1}]", b"[{'value': 1.0}]"))
    report = compare_with_reference(ref, new, workers=1, progress=False)
    assert report["files"]["rows_same_updated_at_but_different"] == 1 and report["defects_suspected"] == 1
    assert report["same_updated_at_but_different_examples"] == [["1000000001", "1", "2024-1.csv", "2024-1.csv"]]
    assert main(["convert-chunks", "compare-reference", "--reference", str(ref), "--output", str(new),
                 "--workers", "1", "--no-progress"]) == 3
    capsys.readouterr()


# --------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------
def test_cli_reports_missing_pyarrow_clearly(tmp_path, capsys, monkeypatch):
    import builtins
    from wearable_project.cli import main

    real_import = builtins.__import__

    def no_pyarrow(name, *args, **kwargs):
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ImportError("No module named 'pyarrow'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pyarrow)
    assert main(["convert-chunks", "run", "--input", str(tmp_path), "--output", str(tmp_path / "o")]) == 2
    assert "requires pyarrow" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_cli_run_and_verify(tmp_path, capsys):
    from wearable_project.cli import main

    chunks = standard_dump(tmp_path)
    out = tmp_path / "cli-out"
    assert main(["convert-chunks", "run", "--input", str(chunks), "--output", str(out), "--workers", "1",
                 "--buckets", "2", "--no-progress"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["verification"]["status"] == "PASS"
    assert main(["convert-chunks", "verify", "--input", str(chunks), "--output", str(out), "--workers", "1",
                 "--no-progress"]) == 0
    capsys.readouterr()
    assert main(["convert-chunks", "run", "--input", str(chunks), "--output", str(out), "--workers", "1",
                 "--no-progress"]) == 2
    for bad in (["--workers", "0"], ["--buckets", "-1"], ["--workers", "x"]):
        with pytest.raises(SystemExit) as excinfo:
            main(["convert-chunks", "run", "--input", str(chunks), "--output", str(tmp_path / "x")] + bad)
        assert excinfo.value.code == 2
    assert not (tmp_path / "x").exists()
