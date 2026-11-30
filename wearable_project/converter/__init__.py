"""
Wearable Data Processing and Modeling project
Converter from the phone-health database dump (``chunk_*.parquet``) to the legacy cumulative monthly export
(``<participant_id>/<YYYY-M>.csv`` + ``export-ended.txt``) consumed by the native processors.
The converter changes only the container, never the content: it reproduces the legacy export byte-for-byte for
rows that did not change in the database. See ``contract`` for the format rules and the evidence behind them.
"""


from wearable_project.converter.contract import CONVERTER_VERSION


__all__ = ["CONVERTER_VERSION"]
