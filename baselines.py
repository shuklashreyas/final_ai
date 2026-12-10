"""
Phase 2 baselines on the full dataset, with train-only preprocessing.

    python baselines.py          # stratified 80/20 holdout
    python baselines.py --cv 5   # stratified 5-fold CV, mean +/- std
"""
import argparse
from functools import partial

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier

from student_project import RandomForest, load_data, preprocess_train_val, train_gb_pipeline

DATA_PATH = "datasets/student-mat.csv"
# Shared split settings for shreyas and I
TEST_SIZE = 0.2
SEED = 42
INNER_FOLDS = 5
MLP_ALPHAS = [1e-3, 1e-2, 1e-1, 1]
MLP_SEEDS = range(5)
ONLINE_BATCHES = 5


def holdout_split(df):
    # Stratify so both parts keep the same share of at-risk students
    at_risk = df["G3"] < 10
    train_df, val_df = train_test_split(
        df, test_size=TEST_SIZE, stratify=at_risk, random_state=SEED
    )
    return train_df, val_df


def cv_splits(df, k):
    # Every student lands in exactly one validation fold
    at_risk = df["G3"] < 10
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
    folds = []
    for train_idx, val_idx in skf.split(df, at_risk):
        folds.append((df.iloc[train_idx], df.iloc[val_idx]))
    return folds


def score(y_true, predictions, probabilities):
    f1 = f1_score(y_true, predictions)
    auc = roc_auc_score(y_true, probabilities)
    return f1, auc


def out_of_fold_probs(fit_predict, X, y):
    # Inner CV on the training fold only, so the validation fold never influences tuning
    skf = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED)
    probs = np.zeros(len(y))
    for fit_idx, held_idx in skf.split(X, y):
        probs[held_idx] = fit_predict(X.iloc[fit_idx], y.iloc[fit_idx], X.iloc[held_idx])
    return probs


def best_threshold(y, probs):
    # Ties go to the lowest cutoff
    return max(np.unique(probs), key=lambda t: f1_score(y, (probs >= t).astype(int)))


def gb_probabilities(X_fit, y_fit, X_new):
    return train_gb_pipeline(X_fit, y_fit).predict_proba(X_new)[:, 1]


def raw_fold_probabilities(fit_predict, train_df, y_train, val_df):
    # Learn how to fill and scale data without using the rows being predicted.
    train, val = preprocess_train_val(train_df, val_df)
    return fit_predict(train.drop(columns="at_risk"), y_train, val.drop(columns="at_risk"))


def select_features(X, y):
    # Drop columns with below-average importance to the training model.
    model = train_gb_pipeline(X, y)
    importance = model.named_steps["classifier"].feature_importances_
    return X.columns[importance >= importance.mean()].tolist()


def selected_gb_probabilities(X_fit, y_fit, X_new):
    # Use the same selected columns for training and prediction.
    columns = select_features(X_fit, y_fit)
    return gb_probabilities(X_fit[columns], y_fit, X_new[columns])


def rf_probabilities(X_fit, y_fit, X_new):
    model = RandomForest(random_state=SEED).fit(X_fit, y_fit)
    # Use the share of trees voting at risk as the probability score.
    return np.mean([tree.predict(X_new) for tree in model.trees], axis=0)


def logistic_probabilities(X_fit, y_fit, X_new):
    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
    return model.fit(X_fit, y_fit).predict_proba(X_new)[:, 1]


def stacking_probabilities(train_df, y_train, val_df):
    base_models = [rf_probabilities, gb_probabilities, logistic_probabilities]
    # Train the combiner on predictions from models that did not see those rows.
    train_scores = np.column_stack([
        out_of_fold_probs(partial(raw_fold_probabilities, model), train_df, y_train)
        for model in base_models
    ])
    # Now use all training rows to fit the models that predict validation scores.
    val_scores = np.column_stack([
        raw_fold_probabilities(model, train_df, y_train, val_df)
        for model in base_models
    ])
    # Give the smaller at-risk group as much total weight as the other group.
    combiner = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
    combiner.fit(train_scores, y_train)
    return combiner.predict_proba(val_scores)[:, 1]


def online_probabilities(train_df, val_df):
    """Return (rows seen, validation probabilities) after each training batch."""
    if len(train_df) < ONLINE_BATCHES:
        raise ValueError("Online learning needs at least five training rows")
    # shortcut: this data has no dates; use dated rows to test real arrival order.
    order = np.random.default_rng(SEED).permutation(len(train_df))
    batches = np.array_split(order, ONLINE_BATCHES)
    initial = train_df.iloc[batches[0]]
    # Choose columns and fill/scale values from the first batch only.
    base, stream = preprocess_train_val(initial, train_df)
    _, val = preprocess_train_val(initial, val_df)
    X_val = val.drop(columns="at_risk")
    # Balance the groups using the first batch, without looking at future labels.
    counts = np.bincount(base["at_risk"], minlength=2)
    weights = {label: len(base) / (2 * max(counts[label], 1)) for label in [0, 1]}
    model = SGDClassifier(
        loss="log_loss", learning_rate="constant", eta0=0.05,
        class_weight=weights, average=True, random_state=SEED,
    )
    history, seen = [], 0
    for indices in batches:
        batch = stream.iloc[indices]
        # Update the existing model instead of starting over with each new batch.
        model.partial_fit(batch.drop(columns="at_risk"), batch["at_risk"], classes=[0, 1])
        seen += len(batch)
        # Score the same validation rows after every update for a fair comparison.
        history.append((seen, model.predict_proba(X_val)[:, 1]))
    return history


def mlp_probabilities(X_fit, y_fit, X_new, alpha):
    # We can average over seeds to smooth out the randomness of the initial weights
    probs = []
    for seed in MLP_SEEDS:
        # One small hidden layer plus early stopping used to limit overfitting
        mlp = MLPClassifier(hidden_layer_sizes=(16,), activation="relu", alpha=alpha,
                            # the default patience of 10 stopped training after around 20 passes
                            early_stopping=True, n_iter_no_change=25, random_state=seed)
        mlp.fit(X_fit, y_fit)
        probs.append(mlp.predict_proba(X_new)[:, 1])
    return np.mean(probs, axis=0)


def tune_mlp(X, y):
    """Pick alpha by inner-CV ROC-AUC, then the F1 best threshold for that alpha."""
    oof = {alpha: out_of_fold_probs(partial(mlp_probabilities, alpha=alpha), X, y) for alpha in MLP_ALPHAS}
    # comparing alphas without depending on any cutoff
    alpha = max(MLP_ALPHAS, key=lambda a: roc_auc_score(y, oof[a]))
    return alpha, best_threshold(y, oof[alpha])


def evaluate(train_df, val_df):
    """Return {model: (f1, roc_auc)} with at_risk=1 as the positive class."""
    train, val = preprocess_train_val(train_df, val_df)
    X_train = train.drop(columns="at_risk")
    y_train = train["at_risk"]
    X_val = val.drop(columns="at_risk")
    y_val = val["at_risk"]

    results = {}

    # Random guessing at the training at-risk rate, which is the baseline/floor any actual model must beat
    dummy = DummyClassifier(strategy="stratified", random_state=SEED)
    dummy.fit(X_train, y_train)
    dummy_preds = dummy.predict(X_val)
    dummy_probs = dummy.predict_proba(X_val)[:, 1]
    results["dummy (stratified)"] = score(y_val, dummy_preds, dummy_probs)

    rf = RandomForest(random_state=SEED)
    rf.fit(X_train.values, y_train.values)
    rf_preds = rf.predict(X_val.values)
    # Scratch RF has no predict_proba. the share of trees voting 1 serves as the score
    tree_votes = [tree.predict(X_val.values) for tree in rf.trees]
    rf_probs = np.mean(tree_votes, axis=0)
    results["scratch RandomForest"] = score(y_val, rf_preds, rf_probs)

    gb = train_gb_pipeline(X_train, y_train)
    gb_preds = gb.predict(X_val)
    gb_probs = gb.predict_proba(X_val)[:, 1]
    results["GradientBoosting"] = score(y_val, gb_preds, gb_probs)
    # Cutoff comes from training-fold prediction, then gets applied to validation
    gb_threshold = best_threshold(y_train, out_of_fold_probs(gb_probabilities, X_train, y_train))
    results["GradientBoosting (tuned)"] = score(y_val, (gb_probs >= gb_threshold).astype(int), gb_probs)

    # the same network scored twice (done so the cutoff's effect is separate from the network's)
    alpha, mlp_threshold = tune_mlp(X_train, y_train)
    mlp_probs = mlp_probabilities(X_train, y_train, X_val, alpha)
    results["MLP"] = score(y_val, (mlp_probs >= 0.5).astype(int), mlp_probs)
    results["MLP (tuned)"] = score(y_val, (mlp_probs >= mlp_threshold).astype(int), mlp_probs)

    # Compare fewer features at both cutoffs to separate selection from tuning.
    columns = select_features(X_train, y_train)
    selected_probs = gb_probabilities(X_train[columns], y_train, X_val[columns])
    selected_oof = out_of_fold_probs(
        partial(raw_fold_probabilities, selected_gb_probabilities), train_df, y_train
    )
    selected_threshold = best_threshold(y_train, selected_oof)
    results["GB selected features"] = score(y_val, (selected_probs >= 0.5).astype(int), selected_probs)
    results["GB selected (tuned)"] = score(
        y_val, (selected_probs >= selected_threshold).astype(int), selected_probs
    )
    print(f"selected {len(columns)}/{X_train.shape[1]} features: {', '.join(columns)}")
    print(f"selected GB cutoff {selected_threshold:.3f}")

    # Show the third model alone to check whether combining models actually helps.
    logistic_probs = logistic_probabilities(X_train, y_train, X_val)
    results["LogisticRegression"] = score(y_val, (logistic_probs >= 0.5).astype(int), logistic_probs)
    stack_probs = stacking_probabilities(train_df, y_train, val_df)
    results["Stacking RF + GB + LR"] = score(y_val, (stack_probs >= 0.5).astype(int), stack_probs)

    # Compare the starting model with the same model after more data arrives.
    for step, (seen, probs) in enumerate(online_probabilities(train_df, val_df), start=1):
        name = f"Online SGD ({step}/{ONLINE_BATCHES})"
        results[name] = score(y_val, (probs >= 0.5).astype(int), probs)
        print(f"{name}: {seen} training rows, F1 {results[name][0]:.3f}, AUC {results[name][1]:.3f}")

    print(f"tuned on train: GB cutoff {gb_threshold:.3f} \n MLP alpha {alpha:g}, cutoff {mlp_threshold:.3f}")
    return results


def format_scores(values):
    # nothing to average here
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{values.mean():.3f} ± {values.std():.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", type=int, default=0, help="number of stratified folds (0 = holdout)")
    args = parser.parse_args()

    df = load_data(DATA_PATH)
    
    if args.cv:
        folds = cv_splits(df, args.cv)
        split_name = f"stratified {args.cv}-fold CV"
    else:
        folds = [holdout_split(df)]
        train_pct = round((1 - TEST_SIZE) * 100)
        test_pct = round(TEST_SIZE * 100)
        split_name = f"stratified {train_pct}%/{test_pct}% holdout"

    at_risk_rate = (df["G3"] < 10).mean()
    print(f"{DATA_PATH}: {len(df)} rows, {at_risk_rate:.1%} at risk, {split_name}, seed={SEED}")

    # Here preporcessing is refit inside each fold
    fold_results = []
    for train_df, val_df in folds:
        fold_results.append(evaluate(train_df, val_df))

    print(f"{'model':<26}{'F1':>16}{'ROC-AUC':>16}")

    
    for name in fold_results[0]:
        f1s = np.array([result[name][0] for result in fold_results])
        aucs = np.array([result[name][1] for result in fold_results])
        print(f"{name:<26}{format_scores(f1s):>16}{format_scores(aucs):>16}")


if __name__ == "__main__":
    main()
