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
        # Find data from the project folder, even when run from somewhere else.
        root = Path(__file__).resolve().parents[1]
        candidates = [
            root / "student-mat-mini.csv",
            root / "datasets" / "student-mat-mini.csv",
            root / "datasets" / "student-mat.csv",
            root / "student-mat.csv",
        ]
        # Use the first file found in this order.
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise FileNotFoundError(f"No dataset found; looked in: {[str(p) for p in candidates]}")
    path = Path(path)
    # The mini file uses commas; the full file uses semicolons.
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
    return preprocess_train_val(df, df)[0]


def preprocess_train_val(train_df, val_df):
    """
    Like preprocess_data, but every statistic comes from train_df only and is then applied to both frames.
    Returns (train_processed, val_processed)
    """
    # Mark students with a final grade below 10 as at risk.
    y_train = (train_df["G3"] < 10).astype(int)
    y_val = (val_df["G3"] < 10).astype(int)

    # Remove grades and the old target so the model cannot see the answer.
    drop_cols = ["G1", "G2", "G3", "at_risk"]
    X_train = train_df.drop(columns=drop_cols, errors="ignore")
    X_val = val_df.drop(columns=drop_cols, errors="ignore")

    num_cols = X_train.select_dtypes(include=np.number).columns
    cat_cols = list(X_train.columns.difference(num_cols))

    # Fill in values come from training rows only so validation rows stay unseen
    # The median is less affected by unusually large or small values.
    fill_values = X_train[num_cols].median().to_dict()
    for c in cat_cols:
        fill_values[c] = X_train[c].mode().iloc[0]
    X_train = X_train.fillna(fill_values)
    X_val = X_val.fillna(fill_values)

    X_train = pd.get_dummies(X_train, columns=cat_cols, dtype=int)
    X_val = pd.get_dummies(X_val, columns=cat_cols, dtype=int)
    # The categories never seen in training get fully 0 dummy columns
    X_val = X_val.reindex(columns=X_train.columns, fill_value=0)

    # Scale both sets with the training min/max
    train_min = X_train.min()
    train_max = X_train.max()
    # Use 1 for constant columns to avoid dividing by zero.
    span = (train_max - train_min).replace(0, 1)
    X_train = (X_train - train_min) / span
    X_val = (X_val - train_min) / span

    X_train["at_risk"] = y_train
    X_val["at_risk"] = y_val
    return X_train, X_val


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
        # Use the same seed to get repeatable results.
        ("classifier", GradientBoostingClassifier(random_state=42)),
    ])
    return model.fit(X_train, y_train)


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None, maxFeatures=None, randomSeedState =None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None
        self.maxFeatures = maxFeatures
        self.randomSeedState = randomSeedState

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        if X.ndim != 2 or 0 in X.shape or not np.isfinite(X).all():
            raise ValueError("X must be a nonempty, finite numeric matrix")
        if y.ndim != 1 or len(y) != len(X) or not np.isin(y, [0, 1]).all():
            raise ValueError("y must contain one binary label per row of X")
        if self.max_depth is not None and (
            not isinstance(self.max_depth, (int, np.integer)) or self.max_depth < 0
        ):
            raise ValueError("max_depth must be a nonnegative integer or None")

        #here I am implementing specific split of features rather than the same everytime (bagging)
        #goal to reduce overfitting even more
        featuresPerSplit = None
        numCols = X.shape[1]
        if self.maxFeatures != None:
            if self.maxFeatures == "sqrt": 
                featuresPerSplit = int(numCols ** .5)
            elif isinstance(self.maxFeatures, (int, np.integer)):
                featuresPerSplit = self.maxFeatures
            else:
                raise ValueError("maxFeatures has to be one of: None, 'sqrt', integer")
        else:
            featuresPerSplit = numCols

        if not 1<= featuresPerSplit <= numCols:
            raise ValueError("maxFeatuures must be between 1 and the number of cols")
        randomSeed =  np.random.default_rng(self.randomSeedState)

        def build(rows, labels, depth):
            # Use the most common label if we stop splitting here.
            prediction = int(np.bincount(labels.astype(int), minlength=2).argmax())
            if np.all(labels == labels[0]) or (
                self.max_depth is not None and depth >= self.max_depth
            ):
                return prediction

            best_score, best_split = float("inf"), None

            feats = None
            if featuresPerSplit == numCols:
                feats = range(numCols)
            else:
                # sorting the features before looping
                feats = np.sort(randomSeed.choice(numCols, size= featuresPerSplit, replace=False))
            for feature in feats:
                values = np.unique(rows[:, feature])
                # Try cuts halfway between different feature values.
                for threshold in values[:-1] / 2 + values[1:] / 2:
                    left = rows[:, feature] <= threshold
                    n_left = int(left.sum())
                    if n_left == 0 or n_left == len(labels):
                        continue
                    p_left, p_right = labels[left].mean(), labels[~left].mean()
                    # Lower scores mean the labels in each group are more alike.
                    score = (
                        n_left * 2 * p_left * (1 - p_left)
                        + (len(labels) - n_left) * 2 * p_right * (1 - p_right)
                    ) / len(labels)
                    if score < best_score:
                        best_score = score
                        best_split = (feature, threshold, left)

            if best_split is None:
                return prediction
            # A split may help only after another split below it.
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
        """Student: implement prediction traversal using self.tree"""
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
            # Follow each split until we reach a final label.
            while isinstance(node, dict):
                branch = "left" if row[node["feature"]] <= node["threshold"] else "right"
                node = node[branch]
            predictions.append(node)
        return np.asarray(predictions, dtype=int)


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42, maxFeatures = None):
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
        self.maxFeatures = maxFeatures
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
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
            # Allow repeated rows so each tree gets its own random sample.
            indices = rng.choice(len(X), size=sample_size, replace=True)
            tree = DecisionTree(maxFeatures= self.maxFeatures, randomSeedState=rng, max_depth=self.max_depth)
            tree.fit(X[indices], y[indices])
            trees.append(tree)
        self.trees = trees
        return self

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        if not self.trees:
            raise ValueError("RandomForest must be fitted before prediction")
        votes = np.asarray([tree.predict(X) for tree in self.trees])
        # Predict 1 only if more than half the trees vote for it; ties give 0.
        return (votes.sum(axis=0) > len(self.trees) / 2).astype(int)
