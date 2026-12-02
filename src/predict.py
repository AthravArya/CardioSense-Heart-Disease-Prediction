import math
import joblib
import numpy as np

from config import (
    CATEGORICAL_COLUMNS,
    MODEL_PATH,
    NUMERIC_COLUMNS,
    PREPROCESSOR_PATH,
)


class HeartDiseasePredictor:
    def __init__(
        self,
        model_path=MODEL_PATH,
        preprocessor_path=PREPROCESSOR_PATH,
    ):
        if not model_path.exists() or not preprocessor_path.exists():
            raise FileNotFoundError(
                "Model artifacts not found. Run `python src/train_ann.py` first."
            )

        import tensorflow as tf

        self.tf_errors = tf.errors
        self.model = tf.keras.models.load_model(model_path)
        self.preprocessor = joblib.load(preprocessor_path)
        self.feature_cols = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

    def predict(self, patient: dict, threshold: float = 0.5) -> dict:
        missing_features = [name for name in self.feature_cols if name not in patient]
        if missing_features:
            raise ValueError(f"Missing patient features: {', '.join(missing_features)}")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")

        values = []
        for name in self.feature_cols:
            try:
                value = float(patient[name])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{name} must be a number.") from error
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
            if name in CATEGORICAL_COLUMNS:
                if not value.is_integer():
                    raise ValueError(f"{name} must be a whole-number category.")
                category_index = CATEGORICAL_COLUMNS.index(name)
                known_categories = self.preprocessor.named_transformers_["cat"].categories_[
                    category_index
                ]
                if value not in known_categories:
                    allowed = ", ".join(str(int(category)) for category in known_categories)
                    raise ValueError(f"{name} must be one of: {allowed}.")
            values.append(value)

        row = np.asarray([values], dtype=np.float64)
        processed = self.preprocessor.transform(row)
        try:
            probability = float(self.model.predict(processed, verbose=0).ravel()[0])
        except self.tf_errors.OpError as error:
            raise RuntimeError(f"TensorFlow prediction failed: {error.message}") from error
        prediction = int(probability >= threshold)
        return {
            "probability": round(probability * 100, 2),
            "prediction": prediction,
            "label": "Heart disease predicted" if prediction else "No heart disease predicted",
        }


def main() -> None:
    predictor = HeartDiseasePredictor()

    patient = {
        "age": 32,
        "sex": 1,
        "cp": 0,
        "trestbps": 125,
        "chol": 120,
        "fbs": 0,
        "restecg": 1,
        "thalach": 120,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 2,
        "ca": 2,
        "thal": 2,
    }

    result = predictor.predict(patient)

    print("\nInput Patient Data:")
    print(patient)
    print(f"\nHeart Disease Probability: {result['probability']}%")
    print(f"Prediction: {result['label']}")


if __name__ == "__main__":
    main()