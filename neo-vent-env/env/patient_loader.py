import pandas as pd
import numpy as np
from env.models import PatientProfile, BPDGrade
from env.lung_simulator import LungState


BPD_GRADE_COMPLIANCE_MAP = {
    # BPD grade -> (compliance_mean, compliance_std) in mL/cmH2O
    BPDGrade.NONE: (1.2, 0.15),
    BPDGrade.MILD: (0.85, 0.20),
    BPDGrade.MODERATE: (0.55, 0.18),
    BPDGrade.SEVERE: (0.30, 0.12),
}


def _value_or_default(value, default):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    return value


def load_patients(csv_path: str = "data/patients.csv") -> list[dict]:
    df = pd.read_csv(csv_path)
    patients = []
    for _, row in df.iterrows():
        bpd = BPDGrade(row["bpd_grade"])
        comp_mean, comp_std = BPD_GRADE_COMPLIANCE_MAP[bpd]

        # MRI-derived lung volume scales compliance
        # Healthy term baby lung volume ~150mL, premature ~30-80mL
        mri_volume = _value_or_default(row.get("mri_lung_volume_ml"), 60.0)
        volume_scaling = mri_volume / 60.0  # Normalise to median

        compliance = max(0.1, np.random.normal(comp_mean, comp_std) * volume_scaling)

        gest_age = _value_or_default(row.get("gestational_age_weeks"), 28.0)
        birth_weight = _value_or_default(row.get("birth_weight_grams"), 1100.0)
        days_of_life = _value_or_default(row.get("days_of_life"), 7)
        trachea_mm = _value_or_default(row.get("trachea_diameter_mm"), 6.0)

        profile = PatientProfile(
            patient_id=str(row["patient_id"]),
            gestational_age_weeks=float(gest_age),
            birth_weight_grams=float(birth_weight),
            days_of_life=int(days_of_life),
            bpd_grade=bpd,
            lung_volume_ml=float(mri_volume),
            trachea_diameter_mm=float(trachea_mm),
        )

        lung_state = LungState(
            compliance=compliance,
            resistance=40.0 if bpd == BPDGrade.SEVERE else 25.0,
            frc=mri_volume * 0.35,
            surfactant=0.3 if bpd in [BPDGrade.SEVERE, BPDGrade.MODERATE] else 0.7,
            time_step=0,
            patient_weight_kg=float(birth_weight) / 1000.0,
        )

        patients.append({"profile": profile, "lung_state": lung_state})

    return patients
