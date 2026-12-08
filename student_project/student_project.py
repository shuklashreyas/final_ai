# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    if path is None:
        # Resolve from the repo root so this works no matter where pytest is run from.
        root = Path(__file__).resolve().parents[1]
        candidates = [
            root / "student-mat-mini.csv",
            root / "datasets" / "student-mat-mini.csv",
            root / "datasets" / "student-mat.csv",
            root / "student-mat.csv",
        ]
        # First existing file wins, in the documented fallback order.
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise FileNotFoundError(f"No dataset found; looked in: {[str(p) for p in candidates]}")
    path = Path(path)
    # The full UCI file is ';'-separated; the mini file is ','-separated.
    sep = "," if "mini" in path.name else ";"
    return pd.read_csv(path, sep=sep)


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    return {"mean_G3": float(df["G3"].mean()), 
    "median_absences": float(df["absences"].median())}


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    return load_data().corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    # target computed from raw G3 prior to any transformation
    y = (df["G3"] < 10).astype(int)
    # The mini CSV ships a precomputed at_risk; drop it so the target never leaks into features.
    X = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")

    num_cols = X.select_dtypes(include=np.number).columns
    cat_cols = X.columns.difference(num_cols)
    # Median rather than mean to prevent skew
    X[num_cols] = X[num_cols].fillna(X[num_cols].median())
    for c in cat_cols:
        X[c] = X[c].fillna(X[c].mode().iloc[0])

    X = pd.get_dummies(X, columns=list(cat_cols), dtype=int)
    span = (X.max() - X.min()).replace(0, 1)
    X = (X - X.min()) / span
    X["at_risk"] = y
    return X


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import GradientBoostingClassifier
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")
    
    colTransformerList = [("num", "passthrough", list(X_train.columns))]
    preprocessor = ColumnTransformer(colTransformerList)
    model = Pipeline([
        ("preprocessor", preprocessor),
        # random_state fixed so results are reproducible
        ("classifier", GradientBoostingClassifier(random_state=42)),
    ])
    return model.fit(X_train, y_train)


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X, y):
        """Build a binary classification tree using weighted Gini impurity."""
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        if X.ndim != 2 or 0 in X.shape or not np.isfinite(X).all():
            raise ValueError("X must be a nonempty, finite numeric matrix")
        if y.ndim != 1 or len(y) != len(X) or not np.isin(y, [0, 1]).all():
            raise ValueError("y must contain one binary label per row of X")
        if self.max_depth is not None and (
            not isinstance(self.max_depth, (int, np.integer)) or self.max_depth < 0
        ):
            raise ValueError("max_depth must be a nonnegative integer or None")

        def build(rows, labels, depth):
            prediction = int(np.bincount(labels.astype(int), minlength=2).argmax())
            if np.all(labels == labels[0]) or (
                self.max_depth is not None and depth >= self.max_depth
            ):
                return prediction

            best_score, best_split = float("inf"), None
            for feature in range(rows.shape[1]):
                values = np.unique(rows[:, feature])
                for threshold in values[:-1] / 2 + values[1:] / 2:
                    left = rows[:, feature] <= threshold
                    n_left = int(left.sum())
                    if n_left == 0 or n_left == len(labels):
                        continue
                    p_left, p_right = labels[left].mean(), labels[~left].mean()
                    score = (
                        n_left * 2 * p_left * (1 - p_left)
                        + (len(labels) - n_left) * 2 * p_right * (1 - p_right)
                    ) / len(labels)
                    if score < best_score:
                        best_score = score
                        best_split = (feature, threshold, left)

            if best_split is None:
                return prediction
            # Allow a zero-gain split so interactions such as XOR can be learned.
            feature, threshold, left = best_split
            return {
                "feature": feature,
                "threshold": threshold,
                "left": build(rows[left], labels[left], depth + 1),
                "right": build(rows[~left], labels[~left], depth + 1),
            }

        self.tree = build(X, y, 0)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        """Traverse the fitted tree and return one binary label per row."""
        if self.tree is None:
            raise ValueError("DecisionTree must be fitted before prediction")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same number of features as training data")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite numeric values")
        predictions = []
        for row in X:
            node = self.tree
            while isinstance(node, dict):
                branch = "left" if row[node["feature"]] <= node["threshold"] else "right"
                node = node[branch]
            predictions.append(node)
        return np.asarray(predictions, dtype=int)


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Train each tree on an independent sample of rows with replacement."""
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        if X.ndim != 2 or 0 in X.shape or not np.isfinite(X).all():
            raise ValueError("X must be a nonempty, finite numeric matrix")
        if y.ndim != 1 or len(y) != len(X) or not np.isin(y, [0, 1]).all():
            raise ValueError("y must contain one binary label per row of X")
        if self.n_estimators <= 0:
            raise ValueError("n_estimators must be positive")
        sample_size = len(X) if self.sample_size is None else self.sample_size
        if not isinstance(sample_size, (int, np.integer)) or sample_size <= 0:
            raise ValueError("sample_size must be a positive integer or None")

        rng = np.random.default_rng(self.random_state)
        trees = []
        for _ in range(self.n_estimators):
            indices = rng.choice(len(X), size=sample_size, replace=True)
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X[indices], y[indices])
            trees.append(tree)
        self.trees = trees
        return self

    def predict(self, X):
        """Return the majority vote per row, choosing class 0 on ties."""
        if not self.trees:
            raise ValueError("RandomForest must be fitted before prediction")
        votes = np.asarray([tree.predict(X) for tree in self.trees])
        return (votes.sum(axis=0) > len(self.trees) / 2).astype(int)
