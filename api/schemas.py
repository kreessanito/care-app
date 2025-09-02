from pydantic import BaseModel, Field
from typing import Literal, Optional

Sex = Literal["male", "female"]

class Demographics(BaseModel):
    age: float
    sex: Sex
    height_cm: float
    weight_kg: float

class Clinical(BaseModel):
    sbp_mean_7d: float
    bp_treated: bool
    smoker: bool
    diabetes: bool

class Lifestyle(BaseModel):
    mvpa_min_week_7d: Optional[float] = None
    sodium_mg_day_7d_avg: Optional[float] = None

class Features(BaseModel):
    demographics: Demographics
    clinical: Clinical
    lifestyle: Lifestyle | None = None

class ScoreRequest(BaseModel):
    version: str = Field("frs-bmi+behavior-v1")
    features: Features

class ScoreResponse(BaseModel):
    version: str
    risk_10yr_clinical: float
    risk_10yr_percent: float
    band: Literal["green","yellow","red"]
    lifestyle: dict
    drivers: list
    recommendations: list
    meta: dict
