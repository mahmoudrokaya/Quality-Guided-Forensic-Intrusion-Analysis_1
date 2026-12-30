"""Selected operations from 03_phase2_step2_clean_datasets.py
Copyright (c) 2026 Mahmoud Rokaya. MIT, see LICENSE-archive.txt.
Source script SHA-256 82a2a8d3b6a6cc134f2b16c1c4940314d7d152fffa502793bfbcddaf0defa89d
Only the listed routines and constants are used. Top-level file operations omitted.
"""
from __future__ import annotations
import re
from collections import Counter
from typing import Iterable, Iterator, Any
from pathlib import Path
import numpy as np
import pandas as pd


MISSING_TEXT_VALUES = {
    "",
    " ",
    "na",
    "n/a",
    "nan",
    "null",
    "none",
    "missing",
    "?",
    "-",
    "--",
    "inf",
    "+inf",
    "-inf",
    "infinity",
    "+infinity",
    "-infinity",
}

BENIGN_LABELS = {
    "benign",
    "normal",
    "normaltraffic",
    "normal traffic",
    "0",
    "false",
    "background",
    "non attack",
    "non-attack",
    "no attack",
}

PROTECTED_COLUMNS = {
    "binary_label",
    "multiclass_label",
    "original_label",
    "source_dataset",
    "source_file",
    "source_row",
}

def normalize_column_name(name: object) -> str:
    text = str(name).strip()
    text = text.replace("\ufeff", "")
    text = re.sub(r"[\s/\\\-().:%]+", "_", text)
    text = re.sub(r"[^a-zA-Z0-9_]+", "", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_").lower()

def make_unique_columns(columns: Iterable[object]) -> list[str]:
    counts: Counter[str] = Counter()
    unique_columns: list[str] = []

    for raw_name in columns:
        normalized = normalize_column_name(raw_name)

        if not normalized:
            normalized = "unnamed_column"

        counts[normalized] += 1

        if counts[normalized] == 1:
            unique_columns.append(normalized)
        else:
            unique_columns.append(
                f"{normalized}_{counts[normalized]}"
            )

    return unique_columns

def normalize_label(value: object) -> str | None:
    if pd.isna(value):
        return None

    text = str(value).strip().lower()
    text = text.replace("\ufeff", "")
    text = text.replace("�", "")
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" _-")

    if not text or text in MISSING_TEXT_VALUES:
        return None

    label_replacements = {
        "ddos attack-hoic": "ddos_hoic",
        "ddos attack-loic-udp": "ddos_loic_udp",
        "ddos attacks-loic-http": "ddos_loic_http",
        "do s": "dos",
        "portscan": "port_scan",
        "web attack brute force": "web_attack_brute_force",
        "web attack xss": "web_attack_xss",
        "web attack sql injection": "web_attack_sql_injection",
        "infilteration": "infiltration",
        "backdoor": "backdoors",
        "normal": "benign",
    }

    text = label_replacements.get(text, text)
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")

    return text or None

def binary_from_label(label: object) -> int | None:
    normalized = normalize_label(label)

    if normalized is None:
        return None

    benign_normalized = {
        normalize_label(item)
        for item in BENIGN_LABELS
    }

    return 0 if normalized in benign_normalized else 1

def detect_label_column(
    columns: Iterable[str],
    candidates: Iterable[str],
) -> str | None:
    normalized_candidates = {
        normalize_column_name(candidate)
        for candidate in candidates
    }

    for column in columns:
        if normalize_column_name(column) in normalized_candidates:
            return column

    # Prefer common variants if exact candidates were not found.
    fallback_patterns = (
        "label",
        "attack_cat",
        "attack_category",
        "category",
        "class",
    )

    for fallback in fallback_patterns:
        if fallback in columns:
            return fallback

    return None

def read_csv_chunks(
    dataset: str,
    file_path: Path,
    chunk_size: int,
    unsw_columns: list[str] | None,
) -> Iterator[pd.DataFrame]:
    common_options = {
        "chunksize": chunk_size,
        "low_memory": False,
        "encoding_errors": "replace",
        "on_bad_lines": "skip",
    }

    if dataset == "UNSW-NB15":
        if not unsw_columns:
            raise ValueError(
                "UNSW-NB15 requires feature names."
            )

        yield from pd.read_csv(
            file_path,
            header=None,
            names=unsw_columns,
            **common_options,
        )
    else:
        try:
            yield from pd.read_csv(
                file_path,
                **common_options,
            )
        except UnicodeDecodeError:
            yield from pd.read_csv(
                file_path,
                encoding="latin-1",
                **common_options,
            )

def clean_string_columns(dataframe: pd.DataFrame) -> None:
    string_columns = dataframe.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in string_columns:
        dataframe[column] = (
            dataframe[column]
            .astype("string")
            .str.strip()
        )

        normalized_missing = (
            dataframe[column]
            .str.lower()
            .isin(MISSING_TEXT_VALUES)
        )

        dataframe.loc[
            normalized_missing,
            column,
        ] = pd.NA

def coerce_numeric_like_columns(
    dataframe: pd.DataFrame,
    protected_columns: set[str],
    threshold: float = 0.95,
) -> None:
    """
    Converts an object column to numeric only when at least 95% of its
    non-missing values can be parsed numerically.
    """

    for column in dataframe.select_dtypes(
        include=["object", "string"]
    ).columns:
        if column in protected_columns:
            continue

        non_missing = dataframe[column].dropna()

        if non_missing.empty:
            continue

        converted = pd.to_numeric(
            non_missing,
            errors="coerce",
        )

        numeric_ratio = converted.notna().mean()

        if numeric_ratio >= threshold:
            dataframe[column] = pd.to_numeric(
                dataframe[column],
                errors="coerce",
            )

def clean_chunk(
    dataset: str,
    chunk: pd.DataFrame,
    source_file: Path,
    source_row_offset: int,
    label_candidates: Iterable[str],
    duplicate_tracker: GlobalDuplicateTracker,
) -> tuple[pd.DataFrame, dict[str, int], str]:
    metrics = {
        "input_rows": len(chunk),
        "empty_rows_removed": 0,
        "duplicate_rows_removed": 0,
        "invalid_label_rows_removed": 0,
        "rows_with_missing_values": 0,
        "infinite_values_replaced": 0,
    }

    chunk.columns = make_unique_columns(chunk.columns)

    # Remove completely unnamed index-like columns.
    removable_unnamed = [
        column
        for column in chunk.columns
        if column.startswith("unnamed")
        and chunk[column].isna().all()
    ]

    if removable_unnamed:
        chunk = chunk.drop(columns=removable_unnamed)

    clean_string_columns(chunk)
    coerce_numeric_like_columns(
        chunk,
        protected_columns=PROTECTED_COLUMNS,
    )

    numeric_columns = chunk.select_dtypes(
        include=[np.number]
    ).columns

    if len(numeric_columns) > 0:
        infinite_mask = np.isinf(
            chunk[numeric_columns].to_numpy(
                dtype=float,
                na_value=np.nan,
            )
        )

        metrics["infinite_values_replaced"] = int(
            infinite_mask.sum()
        )

        chunk[numeric_columns] = chunk[
            numeric_columns
        ].replace(
            [np.inf, -np.inf],
            np.nan,
        )

    empty_row_mask = chunk.isna().all(axis=1)
    metrics["empty_rows_removed"] = int(
        empty_row_mask.sum()
    )
    chunk = chunk.loc[~empty_row_mask].copy()

    label_column = detect_label_column(
        chunk.columns,
        label_candidates,
    )

    if label_column is None:
        raise ValueError(
            f"No label column was detected in {source_file.name}. "
            f"Columns: {list(chunk.columns)}"
        )

    chunk["original_label"] = (
        chunk[label_column]
        .astype("string")
        .str.strip()
    )

    chunk["multiclass_label"] = (
        chunk["original_label"]
        .map(normalize_label)
    )

    chunk["binary_label"] = (
        chunk["original_label"]
        .map(binary_from_label)
    )

    invalid_label_mask = (
        chunk["multiclass_label"].isna()
        | chunk["binary_label"].isna()
    )

    metrics["invalid_label_rows_removed"] = int(
        invalid_label_mask.sum()
    )

    chunk = chunk.loc[
        ~invalid_label_mask
    ].copy()

    chunk["binary_label"] = (
        chunk["binary_label"].astype("int8")
    )

    chunk["source_dataset"] = dataset
    chunk["source_file"] = source_file.name

    chunk["source_row"] = np.arange(
        source_row_offset,
        source_row_offset + len(chunk),
        dtype=np.int64,
    )

    # Remove the original dataset label column only when it is not one
    # of the standardized output label columns.
    if label_column not in PROTECTED_COLUMNS:
        chunk = chunk.drop(columns=[label_column])

    metrics["rows_with_missing_values"] = int(
        chunk.isna().any(axis=1).sum()
    )

    hash_columns = [
        column
        for column in chunk.columns
        if column not in {
            "source_dataset",
            "source_file",
            "source_row",
        }
    ]

    chunk, removed_duplicates = (
        duplicate_tracker.keep_unique(
            dataframe=chunk,
            hash_columns=hash_columns,
        )
    )

    metrics["duplicate_rows_removed"] = (
        removed_duplicates
    )

    # Ensure metadata appears first.
    ordered_first = [
        "source_dataset",
        "source_file",
        "source_row",
        "original_label",
        "multiclass_label",
        "binary_label",
    ]

    remaining_columns = [
        column
        for column in chunk.columns
        if column not in ordered_first
    ]

    chunk = chunk[
        ordered_first + remaining_columns
    ]

    return chunk, metrics, label_column

def save_cleaned_part(
    dataframe: pd.DataFrame,
    output_dir: Path,
    part_number: int,
    output_format: str,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    if output_format == "parquet":
        output_path = (
            output_dir
            / f"cleaned_part_{part_number:05d}.parquet"
        )

        dataframe.to_parquet(
            output_path,
            index=False,
            compression="snappy",
        )

        return output_path

    output_path = (
        output_dir
        / f"cleaned_part_{part_number:05d}.csv.gz"
    )

    dataframe.to_csv(
        output_path,
        index=False,
        compression="gzip",
        encoding="utf-8",
    )

    return output_path
