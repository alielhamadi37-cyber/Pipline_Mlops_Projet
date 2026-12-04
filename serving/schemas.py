import math
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


FEATURE_NAMES: List[str] = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension",
]

SAMPLE_FEATURES: Dict[str, float] = {
    "mean radius": 17.99,
    "mean texture": 10.38,
    "mean perimeter": 122.8,
    "mean area": 1001.0,
    "mean smoothness": 0.1184,
    "mean compactness": 0.2776,
    "mean concavity": 0.3001,
    "mean concave points": 0.1471,
    "mean symmetry": 0.2419,
    "mean fractal dimension": 0.07871,
    "radius error": 1.095,
    "texture error": 0.9053,
    "perimeter error": 8.589,
    "area error": 153.4,
    "smoothness error": 0.006399,
    "compactness error": 0.04904,
    "concavity error": 0.05373,
    "concave points error": 0.01587,
    "symmetry error": 0.03003,
    "fractal dimension error": 0.006193,
    "worst radius": 25.38,
    "worst texture": 17.33,
    "worst perimeter": 184.6,
    "worst area": 2019.0,
    "worst smoothness": 0.1622,
    "worst compactness": 0.6656,
    "worst concavity": 0.7119,
    "worst concave points": 0.2654,
    "worst symmetry": 0.4601,
    "worst fractal dimension": 0.1189,
}


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"features": SAMPLE_FEATURES}}
    )

    features: Dict[str, float] = Field(
        ...,
        description="Dictionnaire des 30 variables numériques attendues par le modèle.",
    )

    @field_validator("features")
    @classmethod
    def validate_features(cls, value: Dict[str, float]) -> Dict[str, float]:
        missing = [name for name in FEATURE_NAMES if name not in value]
        if missing:
            raise ValueError(f"Features manquantes : {missing}")

        for name in FEATURE_NAMES:
            val = value[name]
            if isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"Valeur invalide pour '{name}' : {val}")

        return {name: float(value[name]) for name in FEATURE_NAMES}


class BatchPredictionRequest(BaseModel):
    items: List[PredictionRequest] = Field(..., min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    prediction: int
    diagnosis: str
    probabilities: Dict[str, float]
    model_source: str
    model_version: Optional[str] = None


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_source: Optional[str] = None
    model_name: str
    model_alias: str


class ModelInfoResponse(BaseModel):
    model_loaded: bool
    model_name: str
    model_alias: str
    model_source: Optional[str] = None
    model_version: Optional[str] = None
    run_id: Optional[str] = None
    expected_features: List[str]
