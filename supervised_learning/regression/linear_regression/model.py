"""
LINEAR REGRESSION - Model Implementation
=========================================

WHAT IS LINEAR REGRESSION?
--------------------------
Linear regression is the simplest supervised learning algorithm for
PREDICTING A CONTINUOUS NUMBER. It assumes the relationship between the
input features (X) and the target value (y) can be described by a straight
line (or hyperplane in many dimensions).

MATH INTUITION
--------------
The model tries to learn a linear function:

    y = w0 + w1*x1 + w2*x2 + ... + wn*xn

  - y  : the value we want to predict (e.g. house price)
  - x1 ... xn : the input features (e.g. number of rooms, location, size)
  - w1 ... wn : WEIGHTS (also called coefficients). Each weight tells us
                HOW STRONGLY one feature influences the prediction.
  - w0        : the INTERCEPT (bias). The prediction when all features = 0.

The goal of training is to find the weights (w) that MINIMIZE the error
between the model's predictions and the real target values.

We measure the error using the SUM OF SQUARED ERRORS (SSE):

    SSE = sum( (y_true - y_pred)^2 )            for every training sample

Why squares? Because we don't care if the error is positive or negative;
squaring removes the sign AND penalises large errors much more heavily.

The scikit-learn LinearRegression class finds the optimal weights using the
least-squares solution. This is done mathematically (with a matrix method
called SVD - Singular Value Decomposition) rather than by trial and error.
The optimal weights minimise SSE.

ASSUMPTIONS OF LINEAR REGRESSION
--------------------------------
1. LINEARITY      : the true relationship between X and y is linear.
2. INDEPENDENCE   : the samples are independent of each other.
3. HOMOSCEDASTICITY: the spread of the errors is roughly the same for all
                     feature values.
4. NO PERFECT MULTICOLLINEARITY : features are not perfectly correlated.
5. NORMALITY OF ERRORS (nice to have): residuals are normally distributed.

ADVANTAGES
----------
+ Extremely simple to understand and explain to non-technical people.
+ Fast to train, even on large datasets.
+ Interpretable: each coefficient directly shows the effect of a feature.
+ Needs very little tuning (only one main parameter).

DISADVANTAGES
-------------
- Cannot capture non-linear relationships unless we engineer features.
- Very sensitive to OUTLIERS (one extreme value can shift the line a lot).
- Assumptions are often violated in real-world data.

COMMON USE CASES
----------------
- Predicting house prices, sales, temperatures, stock prices.
- Estimating the effect of one variable on another (inference).
"""

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class LinearRegressionModel:
    """
    A clean, object-oriented wrapper around scikit-learn's LinearRegression.

    This class is the ONLY place where the machine learning logic lives.
    It knows nothing about datasets or web APIs - it only knows how to
    train, predict, evaluate, save and load a linear regression model.
    """

    def __init__(self, fit_intercept: bool = True):
        """
        Initialise the linear regression model.

        PARAMETERS
        ----------
        fit_intercept : bool, default=True
            Whether the model should LEARN an intercept (bias) term (w0).

            - True  -> the line is free to pass through any point in the
                       data, so the model can fit a wider range of shapes.
            - False -> the line is forced through the origin (y = 0 when
                       all features are 0). Only use this when you KNOW the
                       data passes through the origin.

            For almost all real problems you should leave this True.
        """
        # Save the parameter so the model can report it later.
        self.fit_intercept = fit_intercept

        # Create the underlying scikit-learn model.
        # We hand it the parameter so it is applied when training starts.
        self.model = LinearRegression(fit_intercept=fit_intercept)

        # Placeholders that get filled in once we call .fit().
        # 'is_trained' lets the API know whether predictions are possible.
        self.is_trained = False
        self.feature_names = None  # names of the input columns, if provided
        self.target_name = None    # name of the value we are predicting

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names=None, target_name=None):
        """
        Train the model on the provided data.

        During training the model finds the weights (w) that minimise the
        sum of squared errors between predictions and true values.

        PARAMETERS
        ----------
        X : 2D array (n_samples, n_features)
            The input features used to make predictions.
        y : 1D array (n_samples,)
            The TRUE target values the model should learn to reproduce.
        feature_names : list of str, optional
            Names of the columns in X, used for metadata/explainability.
        target_name : str, optional
            A human-readable name for what we are predicting.

        RETURNS
        -------
        self : the trained model (allows method chaining like model.fit().predict()).
        """
        # Delegate the actual math to scikit-learn.
        self.model.fit(X, y)

        # Remember that a trained model is now available.
        self.is_trained = True

        # Store the metadata so it can be reused later (e.g. by the API).
        self.feature_names = list(feature_names) if feature_names is not None else None
        self.target_name = target_name

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions for new samples.

        For every row in X the model computes:  y_pred = X * w + intercept

        PARAMETERS
        ----------
        X : 2D array (n_samples, n_features)
            Must have the SAME number of columns used during training.

        RETURNS
        -------
        y_pred : 1D array (n_samples,)
            The predicted continuous values.

        RAISES
        ------
        RuntimeError : if the model has not been trained yet.
        """
        # Predictions are only meaningful after the weights are learned.
        if not self.is_trained:
            raise RuntimeError(
                "The model has not been trained yet. Call .fit() first."
            )

        return self.model.predict(X)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        """
        Calculate regression metrics that tell us how good the model is.

        METRICS EXPLAINED
        -----------------
        - MAE (Mean Absolute Error):
              average |y_true - y_pred|. Easy to interpret, in the same
              units as the target. Robust to outliers.
        - MSE (Mean Squared Error):
              average (y_true - y_pred)^2. Penalises large errors heavily.
        - RMSE (Root Mean Squared Error):
              sqrt(MSE). Same units as the target but still penalises
              large errors. The most commonly reported regression error.
        - R2 (R-squared / coefficient of determination):
              The PROPORTION of variance in y explained by the model.
              Ranges from 0 (model is no better than using the mean) to 1
              (perfect fit). Can go negative if the model is very bad.

        PARAMETERS
        ----------
        X : 2D array - input features (usually the TEST set).
        y : 1D array - the true target values.

        RETURNS
        -------
        dict : {mae, mse, rmse, r2}
        """
        # Guard against calling evaluate before training.
        if not self.is_trained:
            raise RuntimeError(
                "The model has not been trained yet. Call .fit() first."
            )

        # First, get the model's predictions for these samples.
        y_pred = self.model.predict(X)

        # Compute each metric with the dedicated scikit-learn function.
        mae = mean_absolute_error(y, y_pred)
        mse = mean_squared_error(y, y_pred)
        rmse = mean_squared_error(y, y_pred, squared=False)  # sqrt of MSE
        r2 = r2_score(y, y_pred)

        # Package everything into a dictionary so callers get a clean object.
        return {
            "mae": round(float(mae), 4),
            "mse": round(float(mse), 4),
            "rmse": round(float(rmse), 4),
            "r2": round(float(r2), 4),
        }

    def get_model_info(self) -> dict:
        """
        Return a small dictionary describing the trained model.
        Used by the API's /info-style endpoints and the metadata file.
        """
        # Only coefficients exist after training.
        if not self.is_trained:
            raise RuntimeError(
                "The model has not been trained yet. Call .fit() first."
            )

        # Intercept is a scalar, coefficients are one weight per feature.
        return {
            "algorithm": "Linear Regression",
            "model_type": "Regression",
            "fit_intercept": self.fit_intercept,
            "n_features": self.model.coef_.shape[0],
            "feature_names": self.feature_names,
            "target_name": self.target_name,
            "coefficients": {
                (name if name is not None else f"feature_{i}"): round(float(coef), 4)
                for i, (name, coef) in enumerate(zip(
                    (self.feature_names or []), self.model.coef_
                ))
            },
            "intercept": round(float(self.model.intercept_), 4),
        }

    def save(self, path: str):
        """
        Persist the entire trained model to disk using joblib.

        joblib is the recommended tool for saving scikit-learn models: it
        handles the internal NumPy arrays efficiently and is faster than
        pickle for large models.

        PARAMETERS
        ----------
        path : str - where to save the model file (e.g. "saved_models/model.joblib").
        """
        if not self.is_trained:
            raise RuntimeError("Nothing to save - the model is not trained yet.")

        # joblib.dump writes the object to the given path in one line.
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "LinearRegressionModel":
        """
        Reload a previously saved model from disk.

        This is what allows the FastAPI service to serve predictions right
        after a restart WITHOUT retraining.

        PARAMETERS
        ----------
        path : str - path to the saved model file.

        RETURNS
        -------
        LinearRegressionModel : the restored instance.
        """
        return joblib.load(path)


# A tiny self-test so beginners can verify the model works standalone.
if __name__ == "__main__":
    # Generate some simple fake data: y = 2*x + 1 plus a little noise.
    rng = np.random.RandomState(42)
    X_demo = rng.rand(100, 1) * 10
    y_demo = 2 * X_demo[:, 0] + 1 + rng.randn(100)

    # Train and inspect the model.
    demo = LinearRegressionModel().fit(X_demo, y_demo, feature_names=["x"])
    print("Demo training metrics:", demo.evaluate(X_demo, y_demo))
    print("Learned coefficient (should be ~2):", demo.get_model_info()["coefficients"])
    print("Learned intercept (should be ~1):", demo.get_model_info()["intercept"])
