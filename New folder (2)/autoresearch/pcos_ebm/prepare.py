"""
Fixed data preparation and evaluation utilities for PCOS EBM autoresearch.

This file is the ground-truth harness for the tabular benchmark. During
experimentation, the agent should modify only train.py.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Fixed benchmark constants
# ---------------------------------------------------------------------------

PRIMARY_METRIC = "val_accuracy"
TARGET_ACCURACY = 0.90
RANDOM_STATE = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

ROOT_DIR = Path(__file__).resolve().parents[2]
DATASET_XLSX = ROOT_DIR / "EBM-main" / "PCOS_data_without_infertility.xlsx"
SOURCE_NOTEBOOK = ROOT_DIR / "EBM-main" / "ebm_code.ipynb"
CACHE_DIR = ROOT_DIR / ".cache" / "autoresearch_pcos_ebm"
SPLIT_FILE = CACHE_DIR / "pcos_splits.npz"
METADATA_FILE = CACHE_DIR / "pcos_metadata.json"
SHEET_NAME = "Full_new"

TARGET_COLUMN = "PCOS (Y/N)"
DROP_COLUMNS = ("Sl. No", "Patient File No.")
MEDIAN_IMPUTE_COLUMNS = (
    "Marraige Status (Yrs)",
    "II    beta-HCG(mIU/mL)",
    "AMH(ng/mL)",
    "Fast food (Y/N)",
)

XML_NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
    "docrel": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SplitData:
    X: np.ndarray
    y: np.ndarray
    feature_names: Tuple[str, ...]
    row_ids: np.ndarray

    def column(self, name: str) -> np.ndarray:
        index = self.feature_names.index(name)
        return self.X[:, index]


@dataclass(frozen=True)
class DatasetSplits:
    train: SplitData
    val: SplitData
    test: SplitData


@dataclass(frozen=True)
class Metrics:
    accuracy: float
    balanced_accuracy: float
    f1: float
    roc_auc: float


# ---------------------------------------------------------------------------
# Excel parsing
# ---------------------------------------------------------------------------

def _column_to_index(column_name: str) -> int:
    value = 0
    for char in column_name:
        if char.isalpha():
            value = value * 26 + (ord(char.upper()) - 64)
    return value - 1


def _parse_shared_strings(zf: ZipFile) -> List[str]:
    try:
        root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    except KeyError:
        return []

    values: List[str] = []
    for item in root.findall("main:si", XML_NS):
        parts = [node.text or "" for node in item.iterfind(".//main:t", XML_NS)]
        values.append("".join(parts))
    return values


def _cell_value(cell: ET.Element, shared_strings: Sequence[str]) -> str:
    value_node = cell.find("main:v", XML_NS)
    if value_node is None:
        return ""

    raw_value = value_node.text or ""
    if cell.attrib.get("t") == "s":
        return shared_strings[int(raw_value)]
    return raw_value


def _resolve_sheet_target(workbook_xml: ET.Element, rels_xml: ET.Element, sheet_name: str) -> str:
    relationships = {
        rel.attrib["Id"]: rel.attrib["Target"]
        for rel in rels_xml.findall("rel:Relationship", XML_NS)
    }

    for sheet in workbook_xml.find("main:sheets", XML_NS):
        if sheet.attrib.get("name") != sheet_name:
            continue
        rel_id = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        target = relationships[rel_id]
        return target if target.startswith("xl/") else f"xl/{target}"

    raise KeyError(f"Sheet {sheet_name!r} not found in {DATASET_XLSX}")


def read_excel_rows(path: Path = DATASET_XLSX, sheet_name: str = SHEET_NAME) -> List[Dict[str, str]]:
    with ZipFile(path) as zf:
        shared_strings = _parse_shared_strings(zf)
        workbook_xml = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_xml = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        sheet_target = _resolve_sheet_target(workbook_xml, rels_xml, sheet_name)
        worksheet_xml = ET.fromstring(zf.read(sheet_target))
        rows = worksheet_xml.find("main:sheetData", XML_NS).findall("main:row", XML_NS)

    header_map: Dict[int, str] = {}
    for cell in rows[0].findall("main:c", XML_NS):
        ref = cell.attrib.get("r", "")
        column_name = "".join(ch for ch in ref if ch.isalpha())
        header_map[_column_to_index(column_name)] = _cell_value(cell, shared_strings).strip()

    headers = [header_map[index] for index in sorted(header_map) if header_map[index] != ""]
    patient_index = headers.index("Patient File No.")

    records: List[Dict[str, str]] = []
    for row in rows[1:]:
        cell_map: Dict[int, str] = {}
        for cell in row.findall("main:c", XML_NS):
            ref = cell.attrib.get("r", "")
            column_name = "".join(ch for ch in ref if ch.isalpha())
            cell_map[_column_to_index(column_name)] = _cell_value(cell, shared_strings).strip()

        row_values = [cell_map.get(index, "") for index in sorted(header_map) if header_map[index] != ""]
        if row_values[patient_index] == "":
            continue
        records.append(dict(zip(headers, row_values)))

    return records


# ---------------------------------------------------------------------------
# Cleaning and splitting
# ---------------------------------------------------------------------------

def _coerce_numeric(value: str) -> float:
    if value == "":
        return math.nan
    try:
        return float(value)
    except ValueError:
        return math.nan


def _median_without_nan(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    valid = array[~np.isnan(array)]
    if valid.size == 0:
        raise ValueError("Cannot compute median of all-NaN values")
    return float(np.median(valid))


def load_clean_matrix() -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...], np.ndarray]:
    """
    Reproduce the effective dataset used by ebm_code.ipynb.

    The notebook's merge with the infertility CSV does not enrich the rows
    because the patient identifiers do not align. The resulting model is
    therefore trained on the Excel sheet after cleaning, which is what this
    harness builds deterministically.
    """

    records = read_excel_rows()
    if not records:
        raise RuntimeError(f"No rows were read from {DATASET_XLSX}")

    headers = [name.strip() for name in records[0].keys() if name.strip()]
    numeric_columns = [name for name in headers]

    columns: Dict[str, np.ndarray] = {}
    for column_name in numeric_columns:
        values = [_coerce_numeric(row[column_name]) for row in records]
        columns[column_name] = np.asarray(values, dtype=np.float64)

    for column_name in MEDIAN_IMPUTE_COLUMNS:
        median = _median_without_nan(columns[column_name])
        mask = np.isnan(columns[column_name])
        columns[column_name][mask] = median

    if np.isnan(columns[TARGET_COLUMN]).any():
        raise ValueError("Target column contains missing values after cleaning")

    feature_names = tuple(
        name for name in headers
        if name not in DROP_COLUMNS and name != TARGET_COLUMN
    )
    X = np.column_stack([columns[name] for name in feature_names]).astype(np.float64)
    y = columns[TARGET_COLUMN].astype(np.int64)
    row_ids = columns["Patient File No."].astype(np.int64)

    if np.isnan(X).any():
        raise ValueError("Feature matrix still contains NaN after cleaning")

    return X, y, feature_names, row_ids


def prepare_splits(force: bool = False) -> DatasetSplits:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if SPLIT_FILE.exists() and METADATA_FILE.exists() and not force:
        return load_splits()

    X, y, feature_names, row_ids = load_clean_matrix()

    X_train, X_holdout, y_train, y_holdout, ids_train, ids_holdout = train_test_split(
        X,
        y,
        row_ids,
        test_size=(1.0 - TRAIN_RATIO),
        random_state=RANDOM_STATE,
        stratify=y,
    )

    holdout_fraction = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    X_val, X_test, y_val, y_test, ids_val, ids_test = train_test_split(
        X_holdout,
        y_holdout,
        ids_holdout,
        test_size=holdout_fraction,
        random_state=RANDOM_STATE,
        stratify=y_holdout,
    )

    np.savez_compressed(
        SPLIT_FILE,
        X_train=X_train,
        y_train=y_train,
        ids_train=ids_train,
        X_val=X_val,
        y_val=y_val,
        ids_val=ids_val,
        X_test=X_test,
        y_test=y_test,
        ids_test=ids_test,
        feature_names=np.asarray(feature_names, dtype=object),
    )

    metadata = {
        "dataset_xlsx": str(DATASET_XLSX),
        "source_notebook": str(SOURCE_NOTEBOOK),
        "primary_metric": PRIMARY_METRIC,
        "target_accuracy": TARGET_ACCURACY,
        "random_state": RANDOM_STATE,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "n_rows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "feature_names": list(feature_names),
        "class_balance": {
            "negative": int((y == 0).sum()),
            "positive": int((y == 1).sum()),
        },
    }
    METADATA_FILE.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return load_splits()


def load_splits() -> DatasetSplits:
    payload = np.load(SPLIT_FILE, allow_pickle=True)
    feature_names = tuple(str(name) for name in payload["feature_names"].tolist())

    return DatasetSplits(
        train=SplitData(payload["X_train"], payload["y_train"], feature_names, payload["ids_train"]),
        val=SplitData(payload["X_val"], payload["y_val"], feature_names, payload["ids_val"]),
        test=SplitData(payload["X_test"], payload["y_test"], feature_names, payload["ids_test"]),
    )


def load_or_prepare_splits() -> DatasetSplits:
    if not SPLIT_FILE.exists() or not METADATA_FILE.exists():
        return prepare_splits(force=True)
    return load_splits()


# ---------------------------------------------------------------------------
# Feature helpers and metrics
# ---------------------------------------------------------------------------

def append_features(split: SplitData, new_features: Sequence[Tuple[str, np.ndarray]]) -> SplitData:
    if not new_features:
        return split

    arrays = [split.X]
    names = list(split.feature_names)

    for name, values in new_features:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 1 or values.shape[0] != split.X.shape[0]:
            raise ValueError(f"Feature {name!r} has invalid shape {values.shape}")
        arrays.append(values[:, None])
        names.append(name)

    return SplitData(
        X=np.hstack(arrays),
        y=split.y.copy(),
        feature_names=tuple(names),
        row_ids=split.row_ids.copy(),
    )


def drop_features(split: SplitData, feature_names_to_drop: Sequence[str]) -> SplitData:
    if not feature_names_to_drop:
        return split

    drop_set = set(feature_names_to_drop)
    keep_indices = [index for index, name in enumerate(split.feature_names) if name not in drop_set]
    kept_names = tuple(split.feature_names[index] for index in keep_indices)

    return SplitData(
        X=split.X[:, keep_indices].copy(),
        y=split.y.copy(),
        feature_names=kept_names,
        row_ids=split.row_ids.copy(),
    )


def metric_summary(y_true: np.ndarray, positive_proba: np.ndarray, threshold: float = 0.5) -> Metrics:
    y_pred = (positive_proba >= threshold).astype(np.int64)
    return Metrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        f1=float(f1_score(y_true, y_pred)),
        roc_auc=float(roc_auc_score(y_true, positive_proba)),
    )


def summarize_dataset(splits: DatasetSplits) -> Dict[str, int]:
    return {
        "train_rows": int(splits.train.X.shape[0]),
        "val_rows": int(splits.val.X.shape[0]),
        "test_rows": int(splits.test.X.shape[0]),
        "feature_count": int(splits.train.X.shape[1]),
        "train_positive": int(splits.train.y.sum()),
        "val_positive": int(splits.val.y.sum()),
        "test_positive": int(splits.test.y.sum()),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    splits = prepare_splits(force=True)
    summary = summarize_dataset(splits)

    print("---")
    print(f"primary_metric:    {PRIMARY_METRIC}")
    print(f"target_accuracy:   {TARGET_ACCURACY:.3f}")
    print(f"dataset_rows:      {summary['train_rows'] + summary['val_rows'] + summary['test_rows']}")
    print(f"feature_count:     {summary['feature_count']}")
    print(f"train_rows:        {summary['train_rows']}")
    print(f"val_rows:          {summary['val_rows']}")
    print(f"test_rows:         {summary['test_rows']}")
    print(f"cache_dir:         {CACHE_DIR}")


if __name__ == "__main__":
    main()
