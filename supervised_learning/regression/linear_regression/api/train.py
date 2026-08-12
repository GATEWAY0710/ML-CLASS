"""
LINEAR REGRESSION - Train the model on a REAL dataset
======================================================

This file is the API folder's TRAINING step. It:
    1. Loads a REAL dataset from scikit-learn (the diabetes dataset).
    2. Trains the LinearRegressionModel on it.
    3. Saves the trained model to disk with joblib.

Run it with:
    python train.py

After this, the FastAPI file (main.py) can load the saved model and
serve predictions. Train once, predict many times.
"""

import sys
from pathlib import Path

import joblib
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Add the parent folder to the import path so we can `import model`.
# model.py lives one level above this api/ folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model import LinearRegressionModel  # noqa: E402

# Where the trained model and scaler are saved.
BASE_DIR = Path(__file__).resolve().parent
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
MODEL_PATH = SAVED_MODELS_DIR / "model.joblib"     # trained model
SCALER_PATH = SAVED_MODELS_DIR / "scaler.joblib"   # fitted scaler


def main():
    # 1) Load the REAL scikit-learn diabetes dataset.
    #    442 patients, 10 features (age, sex, bmi, bp, s1..s6), target = disease progression.
    data = load_diabetes()

    # 2) Split into 80% training / 20% testing. The test set stays hidden
    #    so we can honestly measure how well the model generalises.
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    # 3) Standardise the features (mean 0, sd 1).
    #    Fit ONLY on the training data, then transform both sets.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 4) Create the model and train it.
    model = LinearRegressionModel(fit_intercept=True)
    model.fit(
        X_train,
        y_train,
        feature_names=list(data.feature_names),
        target_name="disease_progression",
    )

    # 5) Evaluate on the hidden test set.
    metrics = model.evaluate(X_test, y_test)

    # 6) Save the model and scaler to disk.
    SAVED_MODELS_DIR.mkdir(exist_ok=True)
    model.save(str(MODEL_PATH))
    joblib.dump(scaler, SCALER_PATH)

    # 7) Print a short summary.
    print("=" * 60)
    print("TRAINING COMPLETE (real dataset)")
    print("=" * 60)
    print(f"Dataset : {data.DESCR.splitlines()[1] if hasattr(data, 'DESCR') else 'diabetes'}")
    print(f"Features: {len(data.feature_names)} ({', '.join(data.feature_names)})")
    print(f"Samples : {len(y_train)} train / {len(y_test)} test")
    print(f"Saved   : {MODEL_PATH}")
    print("-" * 60)
    print("TEST METRICS (model never saw this data):")
    print(f"  MAE : {metrics['mae']}")
    print(f"  RMSE: {metrics['rmse']}")
    print(f"  R2  : {metrics['r2']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
