import csv
import joblib
import json
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from config import (
    ARTIFACT_DIR,
    CATEGORICAL_COLUMNS,
    DATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_COLUMNS,
    PREPROCESSOR_PATH,
    RANDOM_SEED,
    TARGET_COLUMN,
)


def load_data(path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    feature_cols = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
    X_rows, y_rows = [], []

    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        for row in reader:
            X_rows.append([float(row[col].strip()) for col in feature_cols])
            y_rows.append(int(float(row[TARGET_COLUMN].strip())))

    return np.array(X_rows, dtype=np.float64), np.array(y_rows, dtype=np.int32)


def build_preprocessor() -> ColumnTransformer:
    num_indices = list(range(len(NUMERIC_COLUMNS)))
    cat_indices = list(
        range(len(NUMERIC_COLUMNS), len(NUMERIC_COLUMNS) + len(CATEGORICAL_COLUMNS))
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", MinMaxScaler(), num_indices),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_indices,
            ),
        ],
        remainder="drop",
    )

    return preprocessor


def build_model(input_size: int, tf):
    regularizer = tf.keras.regularizers.l2(1e-4)
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_size,)),
            tf.keras.layers.Dense(64, use_bias=False, kernel_regularizer=regularizer),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Activation("relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, use_bias=False, kernel_regularizer=regularizer),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Activation("relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(
                16, activation="relu", kernel_regularizer=regularizer
            ),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )


def main() -> None:
    try:
        import tensorflow as tf
    except ImportError:
        raise SystemExit(
            "TensorFlow is required, but its native runtime could not load. "
            "Windows Application Control may be blocking a TensorFlow DLL. "
            "Ask your administrator to allow the runtime or use an approved "
            "environment where TensorFlow is available."
        ) from None

    np.random.seed(RANDOM_SEED)
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    X, y = load_data(DATA_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.15,
        random_state=RANDOM_SEED,
        stratify=y_train,
    )

    preprocessor = build_preprocessor()
    X_fit_processed = preprocessor.fit_transform(X_fit)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    model = build_model(X_fit_processed.shape[1], tf)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=35,
        min_delta=0.001,
        restore_best_weights=True,
    )
    reduce_learning_rate = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=12,
        min_lr=1e-5,
    )
    history = model.fit(
        X_fit_processed,
        y_fit,
        validation_data=(X_val_processed, y_val),
        epochs=500,
        batch_size=32,
        callbacks=[early_stopping, reduce_learning_rate],
        verbose=0,
    )
    test_probs = model.predict(X_test_processed, verbose=0).ravel()
    best_val_auc = max(history.history["val_auc"])

    test_preds = (test_probs >= 0.5).astype(int)
    metrics = {
        "backend": "tensorflow",
        "backend_label": "TensorFlow / Keras",
        "loss_label": "Binary cross-entropy",
        "accuracy": float(accuracy_score(y_test, test_preds)),
        "precision": float(precision_score(y_test, test_preds, zero_division=0)),
        "recall": float(recall_score(y_test, test_preds, zero_division=0)),
        "f1": float(f1_score(y_test, test_preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, test_probs)),
        "confusion_matrix": confusion_matrix(y_test, test_preds).tolist(),
        "test_samples": int(len(y_test)),
        "input_features": int(X_fit_processed.shape[1]),
        "validation_samples": int(len(y_val)),
        "epochs_trained": len(history.history["loss"]),
        "best_validation_auc": float(best_val_auc),
        "threshold": 0.5,
    }

    print(f"Test Accuracy : {metrics['accuracy'] * 100:.2f}%")
    print(f"Test ROC AUC  : {metrics['roc_auc']:.4f}")
    print(f"Test Precision: {metrics['precision']:.4f}")
    print(f"Test Recall   : {metrics['recall']:.4f}")
    print(f"Test F1       : {metrics['f1']:.4f}")
    print(f"Best Val AUC  : {metrics['best_validation_auc']:.4f}")
    print(f"Epochs Trained: {metrics['epochs_trained']}")
    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])
    print("\nClassification Report:")
    print(classification_report(y_test, test_preds, target_names=["Low Risk (0)", "High Risk (1)"]))

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    model.save(MODEL_PATH)
    print(f"Saved Keras model to: {MODEL_PATH}")
    with open(METRICS_PATH, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
    print(f"Saved preprocessor to: {PREPROCESSOR_PATH}")
    print(f"Saved evaluation metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()