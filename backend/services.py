from __future__ import annotations

import io
import sqlite3
from threading import Lock
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).parent / "data"
DB_PATH = DATA_DIR / "oceanintel.db"
DB_WRITE_LOCK = Lock()
UPLOADED_DATASETS: dict[str, pd.DataFrame] = {}

REQUIRED_COLUMNS = {
    "ocean": {"date", "latitude", "longitude", "temperature", "dissolved_oxygen"},
    "fisheries": {"date", "latitude", "longitude", "fish_species", "fish_abundance"},
    "biodiversity": {"date", "latitude", "longitude", "edna_species", "edna_detection"},
}


def _standardize(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = (
        frame.columns.astype(str).str.strip().str.lower().str.replace(" ", "_", regex=False)
    )
    frame = frame.drop_duplicates().replace({"": np.nan, "null": np.nan, "n/a": np.nan})
    if "date" in frame:
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for column in ["latitude", "longitude", "temperature", "salinity", "dissolved_oxygen", "ph", "chlorophyll", "depth", "fish_abundance", "catch_quantity", "edna_detection", "edna_abundance"]:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "latitude" in frame and "longitude" in frame:
        frame = frame[frame["latitude"].between(-90, 90) & frame["longitude"].between(-180, 180)]
    return frame


def validate_dataset(frame: pd.DataFrame, dataset_type: str) -> dict:
    missing = sorted(REQUIRED_COLUMNS[dataset_type] - set(frame.columns))
    return {"valid": not missing and not frame.empty, "missing_columns": missing, "rows": len(frame)}


def validate_upload_quality(frame: pd.DataFrame, dataset_type: str) -> list[str]:
    issues = []
    if frame.empty:
        return ["The CSV contains no data rows."]
    if frame["date"].isna().any():
        issues.append("One or more dates are missing or invalid.")
    if frame["latitude"].isna().any() or frame["longitude"].isna().any():
        issues.append("Every row must contain numeric latitude and longitude values.")
    if not frame["latitude"].between(-90, 90).all() or not frame["longitude"].between(-180, 180).all():
        issues.append("Latitude must be between -90 and 90 and longitude between -180 and 180.")
    for column, label in [("temperature", "temperature"), ("salinity", "salinity"), ("dissolved_oxygen", "dissolved oxygen"), ("ph", "pH"), ("chlorophyll", "chlorophyll"), ("depth", "depth"), ("fish_abundance", "fish abundance"), ("catch_quantity", "catch quantity"), ("edna_detection", "eDNA detection"), ("edna_abundance", "eDNA abundance")]:
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        nonempty = frame[column].notna()
        if values[nonempty].isna().any():
            issues.append(f"{label.title()} contains nonnumeric values.")
    ranges = {"temperature": (-5, 45), "salinity": (0, 45), "dissolved_oxygen": (0, 20), "ph": (0, 14), "chlorophyll": (0, None), "depth": (0, None), "fish_abundance": (0, None), "catch_quantity": (0, None), "edna_detection": (0, 1), "edna_abundance": (0, None)}
    for column, (minimum, maximum) in ranges.items():
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if minimum is not None and (values < minimum).any() or maximum is not None and (values > maximum).any():
            issues.append(f"{column.replace('_', ' ').title()} contains values outside the valid range.")
    for column in ["fish_species", "edna_species"]:
        if column in frame and frame[column].fillna("").astype(str).str.strip().eq("").any():
            issues.append(f"Every row must contain a {column.replace('_', ' ')} value.")
    return issues


def load_demo_data() -> dict[str, pd.DataFrame]:
    datasets = {
        "ocean": pd.read_csv(DATA_DIR / "demo_ocean.csv"),
        "fisheries": pd.read_csv(DATA_DIR / "demo_fisheries.csv"),
        "biodiversity": pd.read_csv(DATA_DIR / "demo_biodiversity.csv"),
    }
    return {key: UPLOADED_DATASETS.get(key, _standardize(value)).copy() for key, value in datasets.items()}


def integrate_data(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    ocean = datasets["ocean"].copy()
    fisheries = datasets["fisheries"].copy()
    biodiversity = datasets["biodiversity"].copy()
    keys = ["date", "latitude", "longitude", "region"]
    integrated = ocean.merge(fisheries[keys + ["fish_species", "fish_abundance", "catch_quantity"]], on=keys, how="outer")
    integrated = integrated.merge(biodiversity[keys + ["edna_species", "edna_detection", "edna_abundance"]], on=keys, how="outer")
    integrated["date"] = pd.to_datetime(integrated["date"], errors="coerce")
    numeric = integrated.select_dtypes(include="number").columns
    integrated[numeric] = integrated[numeric].fillna(integrated[numeric].median(numeric_only=True))
    integrated["region"] = integrated["region"].fillna("Unknown region")
    return integrated.sort_values("date").reset_index(drop=True)


def save_to_sqlite(integrated: pd.DataFrame) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    with DB_WRITE_LOCK:
        with sqlite3.connect(DB_PATH) as connection:
            integrated.to_sql("integrated_observations", connection, if_exists="replace", index=False)


def get_integrated() -> pd.DataFrame:
    data = load_demo_data()
    integrated = integrate_data(data)
    save_to_sqlite(integrated)
    return integrated


def read_upload(file_bytes: bytes, dataset_type: str) -> tuple[pd.DataFrame | None, dict]:
    try:
        raw_frame = pd.read_csv(io.BytesIO(file_bytes))
        raw_rows = len(raw_frame)
        raw_columns = raw_frame.columns.tolist()
        normalized = raw_frame.copy()
        normalized.columns = normalized.columns.astype(str).str.strip().str.lower().str.replace(" ", "_", regex=False)
        normalized = normalized.replace({"": np.nan, "null": np.nan, "n/a": np.nan})
        if "date" in normalized:
            normalized["date"] = pd.to_datetime(normalized["date"], errors="coerce")
        for column in ["latitude", "longitude", "temperature", "salinity", "dissolved_oxygen", "ph", "chlorophyll", "depth", "fish_abundance", "catch_quantity", "edna_detection", "edna_abundance"]:
            if column in normalized:
                normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
        result = validate_dataset(normalized, dataset_type)
        if not result["valid"]:
            return None, result
        quality_issues = validate_upload_quality(normalized, dataset_type)
        if quality_issues:
            return None, {**result, "valid": False, "quality_issues": quality_issues, "error": "CSV rejected because validation found invalid data."}
        frame = _standardize(raw_frame)
    except Exception as error:
        return None, {"valid": False, "error": f"Could not read CSV: {error}"}
    result = validate_dataset(frame, dataset_type)
    if not result["valid"]:
        return None, result
    numeric_columns = frame.select_dtypes(include="number").columns
    missing_values = int(frame[numeric_columns].isna().sum().sum()) if len(numeric_columns) else 0
    frame = frame.copy()
    for column in numeric_columns:
        frame[column] = frame[column].fillna(frame[column].median())
    result.update({
        "source_rows": raw_rows,
        "cleaned_rows": len(frame),
        "duplicate_rows_removed": max(0, raw_rows - len(_standardize(raw_frame.drop_duplicates()))),
        "missing_numeric_values_filled": missing_values,
        "detected_columns": raw_columns,
        "coordinate_validation": "passed",
        "quality_check": "passed",
    })
    return frame, result


def store_upload(frame: pd.DataFrame, dataset_type: str) -> None:
    UPLOADED_DATASETS[dataset_type] = frame.copy()


def json_records(frame: pd.DataFrame) -> list[dict]:
    safe = frame.copy()
    for column in safe.select_dtypes(include=["datetime64[ns]"]).columns:
        safe[column] = safe[column].dt.strftime("%Y-%m-%d")
    return safe.replace({np.nan: None}).to_dict(orient="records")
