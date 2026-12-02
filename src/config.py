from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "heart.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "heart_disease_ann.keras"
PREPROCESSOR_PATH = ARTIFACT_DIR / "preprocessor.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

TARGET_COLUMN = "target"

NUMERIC_COLUMNS = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
]

CATEGORICAL_COLUMNS = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
]

RANDOM_SEED = 42