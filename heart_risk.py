# heart_risk.py
# Framingham 10-year GENERAL CVD risk (BMI model) + Lifestyle Score + coaching
# Sources (coefficients, S0, formula shape):
#   Framingham Heart Study – General CVD risk functions, BMI/simple model (2008). 
#   https://www.framinghamheartstudy.org/fhs-risk-functions/cardiovascular-disease-10-year-risk/
#   (men S0=0.88431, mean=23.9388; women S0=0.94833, mean=26.0145; betas per table)  [see chat for citation]

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, Any, Optional

# -----------------------------
# Core constants (BMI model)
# -----------------------------
COEF_BMI = {
    "male": {
        "s0_10": 0.88431,
        "mean": 23.9388,
        "ln_age": 3.11296,
        "ln_bmi": 0.79277,
        "ln_sbp_treated": 1.92672,
        "ln_sbp_untreated": 1.85508,
        "smoker": 0.70953,
        "diabetes": 0.53160,
    },
    "female": {
        "s0_10": 0.94833,
        "mean": 26.0145,
        "ln_age": 2.72107,
        "ln_bmi": 0.51125,
        "ln_sbp_treated": 2.88267,
        "ln_sbp_untreated": 2.81291,
        "smoker": 0.61868,
        "diabetes": 0.77763,
    },
}

# -----------------------------
# Dataclasses for clarity
# -----------------------------
@dataclass
class Demographics:
    age: float
    sex: str               # "male" | "female"
    height_cm: Optional[float] = None
    weight_kg: Optional[float] = None

@dataclass
class Clinical:
    sbp_mean_7d: float     # systolic BP (mmHg), 7-day average
    bp_treated: bool
    smoker: bool
    diabetes: bool

@dataclass
class Lifestyle:
    mvpa_min_week_7d: Optional[float] = None     # minutes of moderate+ activity in last 7 days
    sodium_mg_day_7d_avg: Optional[float] = None # avg daily sodium, last 7 days


# -----------------------------
# Utility helpers
# -----------------------------
def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def safe_ln(x: float) -> float:
    if x is None or x <= 0:
        raise ValueError(f"Natural log undefined for value {x}")
    return math.log(x)

def compute_bmi(height_cm: Optional[float], weight_kg: Optional[float]) -> float:
    if height_cm is None or weight_kg is None:
        raise ValueError("height_cm and weight_kg are required to compute BMI")
    h_m = height_cm / 100.0
    if h_m <= 0:
        raise ValueError("height_cm must be > 0")
    return weight_kg / (h_m * h_m)


# -----------------------------
# Framingham 10-year GENERAL CVD risk (BMI model)
# -----------------------------
def framingham_bmi_risk_10yr(
    *, age: float, sex: str, bmi: float, sbp: float, bp_treated: bool, smoker: bool, diabetes: bool
) -> float:
    """
    Returns 10-year GENERAL CVD risk as a probability in [0,1].
    Implements the D'Agostino 2008 general CVD BMI/simple model (sex-specific).
    Formula: risk = 1 - S0(10) ** exp( LP - mean ), where
      LP = sum[ beta_i * X_i ], with X_i = ln(age), ln(bmi), ln(sbp treated/untreated), smoker(0/1), diabetes(0/1)
    """
    sex = sex.lower()
    if sex not in ("male", "female"):
        raise ValueError("sex must be 'male' or 'female'")
    if age <= 0 or sbp <= 0 or bmi <= 0:
        raise ValueError("age, sbp, and bmi must be > 0")

    c = COEF_BMI[sex]
    ln_age = safe_ln(age)
    ln_bmi = safe_ln(bmi)
    ln_sbp = safe_ln(sbp)

    beta_sbp = c["ln_sbp_treated"] if bp_treated else c["ln_sbp_untreated"]

    lp = (
        c["ln_age"] * ln_age
        + c["ln_bmi"] * ln_bmi
        + beta_sbp * ln_sbp
        + (c["smoker"] if smoker else 0.0)
        + (c["diabetes"] if diabetes else 0.0)
    )

    risk = 1.0 - (c["s0_10"] ** math.exp(lp - c["mean"]))
    return clamp(risk, 0.0, 1.0)


# -----------------------------
# Lifestyle score (0–100) for coaching (does NOT change the clinical risk)
# -----------------------------
def lifestyle_activity_subscore(mvpa_min_week: Optional[float]) -> float:
    if mvpa_min_week is None:
        return 50.0  # neutral if missing
    mvpa = max(0.0, mvpa_min_week)
    return clamp((mvpa / 150.0) * 100.0, 0.0, 100.0)

def lifestyle_sodium_subscore(sodium_mg_day_avg: Optional[float]) -> float:
    # 100 at <=1500 mg; 50 at 2300 mg; 0 at >=4000 mg; piecewise linear
    if sodium_mg_day_avg is None:
        return 50.0  # neutral if missing
    s = max(0.0, sodium_mg_day_avg)
    if s <= 1500:
        return 100.0
    if s >= 4000:
        return 0.0
    if s <= 2300:
        # 1500 -> 100, 2300 -> 50 (drop 50 across 800 mg)
        return 100.0 - (s - 1500.0) * (50.0 / 800.0)
    # 2300 -> 50, 4000 -> 0 (drop 50 across 1700 mg)
    return 50.0 - (s - 2300.0) * (50.0 / 1700.0)

def compute_lifestyle_score(mvpa_min_week: Optional[float], sodium_mg_day_avg: Optional[float]) -> Dict[str, float]:
    A = lifestyle_activity_subscore(mvpa_min_week)
    S = lifestyle_sodium_subscore(sodium_mg_day_avg)
    L = clamp(0.6 * A + 0.4 * S, 0.0, 100.0)
    return {"activity_subscore": A, "sodium_subscore": S, "lifestyle_score": L}


# -----------------------------
# Banding + coaching (driven by lifestyle & clinical flags)
# -----------------------------
def risk_band(prob: float) -> str:
    if prob < 0.05:
        return "green"
    if prob < 0.20:
        return "yellow"
    return "red"

def coaching_recommendations(
    *, sbp: float, mvpa_min_week: Optional[float], sodium_mg_day_avg: Optional[float]
) -> Dict[str, Any]:
    recs = []
    drivers = []

    # BP driver
    if sbp >= 130:
        drivers.append({"factor": "sbp", "why": f"sbp_mean_7d={round(sbp,1)}"})
        recs.append({
            "id": "bp_home_plan",
            "title": "Tighten home BP routine",
            "how": "Measure 3×/week (morning, seated 5 min). Aim <130 mmHg. Keep sodium <2000 mg/day."
        })

    # Activity driver
    if mvpa_min_week is None:
        drivers.append({"factor": "activity", "why": "mvpa not logged last 7d"})
        recs.append({
            "id": "activity_log_start",
            "title": "Start logging activity",
            "how": "Turn on activity logging and aim for ≥150 min/week of brisk movement."
        })
    else:
        if mvpa_min_week < 150:
            delta = int(max(0, 150 - mvpa_min_week))
            sessions = max(2, min(5, math.ceil(delta / 20)))
            drivers.append({"factor": "activity", "why": f"mvpa={int(mvpa_min_week)}<150"})
            recs.append({
                "id": "activity_boost",
                "title": f"+{delta} min MVPA/week",
                "how": f"Try {sessions}×{int(math.ceil(delta/sessions))}-min brisk walks or cycles."
            })

    # Sodium driver
    if sodium_mg_day_avg is None:
        drivers.append({"factor": "sodium", "why": "diet sodium not logged last 7d"})
        recs.append({
            "id": "sodium_log_start",
            "title": "Track sodium for a week",
            "how": "Log meals for 7 days to estimate your average sodium intake."
        })
    else:
        if sodium_mg_day_avg > 2300:
            cut = int(min(1000, sodium_mg_day_avg - 2300))
            drivers.append({"factor": "sodium", "why": f"avg={int(sodium_mg_day_avg)}mg>2300"})
            recs.append({
                "id": "sodium_cut",
                "title": f"Reduce sodium by ~{cut} mg/day",
                "how": "Swap processed snacks for fresh options; choose low-sodium canned items; taste before salting."
            })

    return {"drivers": drivers, "recommendations": recs}


# -----------------------------
# Public scoring function (single call)
# -----------------------------
def score_v1(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Expects:
      payload = {
        "version": "frs-bmi+behavior-v1",
        "features": {
          "demographics": {"age": ..., "sex": "male|female", "height_cm": ..., "weight_kg": ...},
          "clinical": {"sbp_mean_7d": ..., "bp_treated": ..., "smoker": ..., "diabetes": ...},
          "lifestyle": {"mvpa_min_week_7d": ..., "sodium_mg_day_7d_avg": ...}
        }
      }
    Returns dict with clinical risk %, lifestyle score, band, drivers, and recs.
    """
    if payload.get("version") != "frs-bmi+behavior-v1":
        raise ValueError("Unsupported version (expected 'frs-bmi+behavior-v1')")

    f = payload["features"]
    demo = f["demographics"]
    clin = f["clinical"]
    life = f.get("lifestyle", {})

    age = float(demo["age"])
    sex = str(demo["sex"]).lower()
    height_cm = demo.get("height_cm")
    weight_kg = demo.get("weight_kg")
    bmi = compute_bmi(height_cm, weight_kg)

    sbp = float(clin["sbp_mean_7d"])
    bp_treated = bool(clin["bp_treated"])
    smoker = bool(clin["smoker"])
    diabetes = bool(clin["diabetes"])

    mvpa = life.get("mvpa_min_week_7d")
    sodium = life.get("sodium_mg_day_7d_avg")

    # Clinical risk (Framingham BMI/simple model)
    risk = framingham_bmi_risk_10yr(
        age=age, sex=sex, bmi=bmi, sbp=sbp, bp_treated=bp_treated, smoker=smoker, diabetes=diabetes
    )

    # Lifestyle score (coaching only)
    life_scores = compute_lifestyle_score(mvpa, sodium)

    # Banding + coaching
    band = risk_band(risk)
    coaching = coaching_recommendations(sbp=sbp, mvpa_min_week=mvpa, sodium_mg_day_avg=sodium)

    out = {
        "version": "frs-bmi+behavior-v1",
        "risk_10yr_clinical": round(risk, 4),               # probability 0–1
        "risk_10yr_percent": round(risk * 100.0, 1),        # convenience
        "band": band,
        "lifestyle": {
            "score": round(life_scores["lifestyle_score"]),
            "activity_subscore": round(life_scores["activity_subscore"]),
            "sodium_subscore": round(life_scores["sodium_subscore"]),
        },
        "drivers": coaching["drivers"],
        "recommendations": coaching["recommendations"],
        "meta": {
            "model": "Framingham 2008 general CVD (BMI/simple)",
            "units": {"sbp": "mmHg", "sodium": "mg/day"},
            "disclaimer": "Educational use only. Not a diagnosis or treatment plan.",
            "notes": "Validated clinical risk is shown as-is (not modified by lifestyle).",
        },
    }

    # Soft guardrail: the validated age range is 30–74 for this model
    if age < 30 or age > 74:
        out.setdefault("meta", {}).setdefault("warnings", []).append("Age outside validated range (30–74).")

    return out


# -----------------------------
# Quick demo
# -----------------------------
if __name__ == "__main__":
    example = {
        "version": "frs-bmi+behavior-v1",
        "features": {
            "demographics": {"age": 47, "sex": "male", "height_cm": 178, "weight_kg": 92},
            "clinical": {"sbp_mean_7d": 136, "bp_treated": False, "smoker": True, "diabetes": False},
            "lifestyle": {"mvpa_min_week_7d": 90, "sodium_mg_day_7d_avg": 3200},
        },
    }
    result = score_v1(example)
    import json
    print(json.dumps(result, indent=2))
