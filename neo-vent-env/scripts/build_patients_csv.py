from __future__ import annotations

import csv
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pydicom
from pydicom.filebase import DicomBytesIO


ZIP_PATH = Path("/home/shogun/Documents/scaler-hackathon/BPD-Neo-data.zip")
OUT_PATH = Path("data/patients.csv")


def parse_age_to_days(age_str: Optional[str]) -> Optional[int]:
    if not age_str:
        return None
    match = re.match(r"^(\d+)([DWMY])$", age_str.strip())
    if not match:
        return None
    value = int(match.group(1))
    unit = match.group(2)
    if unit == "D":
        return value
    if unit == "W":
        return value * 7
    if unit == "M":
        return value * 30
    if unit == "Y":
        return value * 365
    return None


def estimate_gestational_age_weeks(weight_kg: float) -> float:
    ga = 22.0 + (weight_kg * 8.0)
    return float(max(24.0, min(36.0, ga)))


def estimate_bpd_grade(weight_kg: float) -> str:
    if weight_kg < 0.8:
        return "severe"
    if weight_kg < 1.1:
        return "moderate"
    if weight_kg < 1.5:
        return "mild"
    return "none"


def estimate_trachea_diameter_mm(weight_kg: float) -> float:
    diameter = 3.5 + (weight_kg * 1.5)
    return float(max(3.5, min(7.0, diameter)))


def estimate_lung_volume_ml(
    rows: int,
    cols: int,
    spacing_xy: Tuple[float, float],
    slice_thickness: float,
    num_slices: int,
) -> float:
    fov_mm3 = rows * cols * spacing_xy[0] * spacing_xy[1] * slice_thickness * num_slices
    fov_ml = fov_mm3 / 1000.0
    lung_ml = fov_ml * 0.15
    return float(max(30.0, min(150.0, lung_ml)))


def pick_series(series_map: Dict[str, List[str]]) -> Tuple[str, List[str]]:
    series_id = max(series_map.keys(), key=lambda k: len(series_map[k]))
    return series_id, series_map[series_id]


def load_dicom_header(zipf: zipfile.ZipFile, name: str):
    with zipf.open(name) as handle:
        data = handle.read()
    return pydicom.dcmread(DicomBytesIO(data), stop_before_pixels=True)


def build_patients_csv(zip_path: Path, out_path: Path) -> int:
    name_pattern = re.compile(r"^DICOM-data/(BPD-Neo-\d+)/(SER\d+)/[^/]+\.dcm$")

    patient_series: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    with zipfile.ZipFile(zip_path, "r") as zipf:
        for name in zipf.namelist():
            match = name_pattern.match(name)
            if not match:
                continue
            patient_id = match.group(1)
            series_id = match.group(2)
            patient_series[patient_id][series_id].append(name)

        rows = []
        for patient_id, series_map in sorted(patient_series.items()):
            series_id, files = pick_series(series_map)
            sample = files[0]
            ds = load_dicom_header(zipf, sample)

            patient_tag = str(getattr(ds, "PatientID", patient_id)).strip() or patient_id
            sex = str(getattr(ds, "PatientSex", "U")).strip() or "U"
            age_days = parse_age_to_days(getattr(ds, "PatientAge", None))

            weight_kg = getattr(ds, "PatientWeight", None)
            try:
                weight_kg = float(weight_kg) if weight_kg is not None else None
            except Exception:
                weight_kg = None
            if weight_kg is None or weight_kg <= 0:
                weight_kg = 1.1

            gest_age_weeks = estimate_gestational_age_weeks(weight_kg)
            days_of_life = age_days if age_days is not None else 7

            rows_val = int(getattr(ds, "Rows", 256))
            cols_val = int(getattr(ds, "Columns", 256))
            pixel_spacing = getattr(ds, "PixelSpacing", [1.0, 1.0])
            try:
                spacing_xy = (float(pixel_spacing[0]), float(pixel_spacing[1]))
            except Exception:
                spacing_xy = (1.0, 1.0)
            slice_thickness = getattr(ds, "SliceThickness", None)
            if slice_thickness is None:
                slice_thickness = getattr(ds, "SpacingBetweenSlices", 1.0)
            try:
                slice_thickness = float(slice_thickness)
            except Exception:
                slice_thickness = 1.0

            lung_volume_ml = estimate_lung_volume_ml(
                rows=rows_val,
                cols=cols_val,
                spacing_xy=spacing_xy,
                slice_thickness=slice_thickness,
                num_slices=len(files),
            )

            bpd_grade = estimate_bpd_grade(weight_kg)
            trachea_mm = estimate_trachea_diameter_mm(weight_kg)

            if bpd_grade == "severe":
                fio2_at_36wks = 0.70
                support = "HFOV"
            elif bpd_grade == "moderate":
                fio2_at_36wks = 0.50
                support = "SIMV"
            elif bpd_grade == "mild":
                fio2_at_36wks = 0.35
                support = "NIV"
            else:
                fio2_at_36wks = 0.25
                support = "CPAP"

            rows.append(
                {
                    "patient_id": patient_tag,
                    "gestational_age_weeks": round(gest_age_weeks, 1),
                    "birth_weight_grams": round(weight_kg * 1000.0, 1),
                    "days_of_life": int(days_of_life),
                    "bpd_grade": bpd_grade,
                    "sex": sex,
                    "mri_lung_volume_ml": round(lung_volume_ml, 1),
                    "trachea_diameter_mm": round(trachea_mm, 2),
                    "fio2_at_36wks": round(fio2_at_36wks, 2),
                    "respiratory_support_type": support,
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "patient_id",
                "gestational_age_weeks",
                "birth_weight_grams",
                "days_of_life",
                "bpd_grade",
                "sex",
                "mri_lung_volume_ml",
                "trachea_diameter_mm",
                "fio2_at_36wks",
                "respiratory_support_type",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    return len(rows)


if __name__ == "__main__":
    count = build_patients_csv(ZIP_PATH, OUT_PATH)
    print(f"Wrote {count} patients to {OUT_PATH}")
