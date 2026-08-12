"""
LINEAR REGRESSION - Dummy Dataset Demo
======================================

This file creates a SMALL FAKE dataset by ourselves, trains the
LinearRegressionModel on it, and prints the predictions.

The point is to SEE the model learning in the simplest possible way.

Run it with:
    python sample_dataset.py

THE FAKE DATA
-------------
We invent the formula:   y = 2 * x + 1
- 100 x values evenly spaced from 0 to 10.
- y is exactly 2*x + 1, plus a tiny bit of random noise.
The model should discover something close to y = 2*x + 1 on its own.
"""

import numpy as np

from model import LinearRegressionModel


def make_dummy_data(n=100):
    """
    Create our own tiny fake dataset.

    PARAMETERS
    ----------
    n : int, default=100
        How many fake samples to create.

    RETURNS
    -------
    X : array (n, 1) - one feature: the x values.
    y : array (n,)   - the target: 2*x + 1 plus a little noise.
    """
    # 100 x values evenly spread between 0 and 10.
    # .reshape(-1, 1) turns a 1D list into a column, which sklearn expects.
    X = np.linspace(0, 10, n).reshape(-1, 1)

    # The TRUE formula we invented (this is what the model must learn).
    # A fixed random seed makes the demo reproducible every time.
    rng = np.random.RandomState(42)
    y = 2 * X[:, 0] + 1 + rng.normal(0, 1, n)

    return X, y


def main():
    # 1) Build the fake dataset.
    X, y = make_dummy_data(n=100)

    # 2) Create the model and train it on the fake data.
    model = LinearRegressionModel(fit_intercept=True)
    model.fit(X, y, feature_names=["x"], target_name="y")

    # 3) Evaluate and predict on the same data (it is only a demo).
    metrics = model.evaluate(X, y)
    info = model.get_model_info()
    predictions = model.predict(X)

    # 4) Print the results so the learning is visible.
    print("=" * 60)
    print("DUMMY DATA DEMO")
    print("=" * 60)
    print(f"True formula  : y = 2 * x + 1")
    print(f"Learned model : y = {info['coefficients']['x']} * x + {info['intercept']}")
    print(f"R2 on this data: {metrics['r2']}")
    print("-" * 60)
    print("First 5 predictions vs true values:")
    print("    x       predicted     true")
    for i in range(5):
        print(f"    {X[i, 0]:6.2f}    {predictions[i]:10.2f}    {y[i]:6.2f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
