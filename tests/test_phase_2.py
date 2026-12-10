import numpy as np
import pandas as pd
import pytest
from functools import partial

import baselines
from student_project import load_data, preprocess_train_val

file = "datasets/student-mat.csv"


def test_preprocess_stats_come_from_train_rows_only():
    df = load_data(file)
    train = df.iloc[:300].copy()
    val = df.iloc[300:].copy()
    # Plant an outlier, a missing value, and an unseen category in validation only
    val.loc[val.index[0], "absences"] = 10_000
    val.loc[val.index[1], "age"] = np.nan
    val.loc[val.index[2], "Mjob"] = "astronaut"

    train_out, val_out = preprocess_train_val(train, val)
    train_out_clean, _ = preprocess_train_val(train, df.iloc[300:])

    # testing the case where rows leaked into the statistics. the planted values would change training output
    pd.testing.assert_frame_equal(train_out, train_out_clean)
    assert list(val_out.columns) == list(train_out.columns)
    assert "Mjob_astronaut" not in val_out.columns

    # The outlier is scaled with the training min/max so it lands far above 1
    abs_min = train["absences"].min()
    abs_max = train["absences"].max()
    expected_absences = (10_000 - abs_min) / (abs_max - abs_min)
    assert np.isclose(val_out["absences"].iloc[0], expected_absences)

    # The missing age is filled with the training median then scaled
    age_min = train["age"].min()
    age_max = train["age"].max()
    expected_age = (train["age"].median() - age_min) / (age_max - age_min)
    assert np.isclose(val_out["age"].iloc[1], expected_age)

    mjob_dummies = val_out.filter(like="Mjob_")
    assert mjob_dummies.iloc[2].sum() == 0
    assert not {"G1", "G2", "G3"} & set(val_out.columns)
    expected_target = (val["G3"] < 10).astype(int)
    assert val_out["at_risk"].tolist() == expected_target.tolist()


def test_tuning_never_sees_validation_fold(monkeypatch):
    train_df, val_df = baselines.holdout_split(load_data(file))
    chosen = []

    def record(tune):
        def wrapper(*args):
            result = tune(*args)
            chosen.append(result)
            return result
        return wrapper

    # Every cutoff and (alpha, cutoff) pick that evaluate makes gets recorded
    monkeypatch.setattr(baselines, "best_threshold", record(baselines.best_threshold))
    monkeypatch.setattr(baselines, "tune_mlp", record(baselines.tune_mlp))

    baselines.evaluate(train_df, val_df)
    picks = list(chosen)
    chosen.clear()

    # Flip who is at risk in validation and scramble a feature 
    #any peeking would change the picks
    scrambled = val_df.copy()
    scrambled["G3"] = 20 - scrambled["G3"]
    scrambled["absences"] = scrambled["absences"].values[::-1]
    baselines.evaluate(train_df, scrambled)

    assert chosen == picks


def test_feature_selection_keeps_signal_and_drops_unused_features():
    # Only the signal column matches the labels; the other columns should be dropped.
    y = pd.Series([0, 1] * 30)
    X = pd.DataFrame({"signal": y, "noise": np.random.default_rng(42).random(60), "constant": 1})
    assert baselines.select_features(X, y) == ["signal"]
    probs = baselines.selected_gb_probabilities(X, y, X.iloc[:4])
    np.testing.assert_array_equal(probs >= 0.5, y.iloc[:4])


def test_selection_and_preprocessing_are_refit_inside_inner_folds(monkeypatch):
    train_df, val_df = baselines.holdout_split(load_data(file))
    preprocessing_calls, selection_rows = [], []
    original_preprocess = baselines.preprocess_train_val
    original_select = baselines.select_features

    # Record row IDs to catch validation rows being used during training.
    def record_preprocess(train, held):
        assert set(train.index).isdisjoint(held.index)
        assert set(train.index).isdisjoint(val_df.index)
        assert set(held.index).isdisjoint(val_df.index)
        preprocessing_calls.append((set(train.index), set(held.index)))
        return original_preprocess(train, held)

    def record_select(X, y):
        selection_rows.append(set(X.index))
        return original_select(X, y)

    monkeypatch.setattr(baselines, "preprocess_train_val", record_preprocess)
    monkeypatch.setattr(baselines, "select_features", record_select)
    probs = baselines.out_of_fold_probs(
        partial(baselines.raw_fold_probabilities, baselines.selected_gb_probabilities),
        train_df, (train_df["G3"] < 10).astype(int),
    )
    assert len(selection_rows) == baselines.INNER_FOLDS
    assert selection_rows == [fit_rows for fit_rows, _ in preprocessing_calls]
    assert set.union(*(held_rows for _, held_rows in preprocessing_calls)) == set(train_df.index)
    assert len(probs) == len(train_df) and np.isfinite(probs).all()


def test_stacking_uses_all_three_models_without_training_on_held_rows(monkeypatch):
    train, val = baselines.holdout_split(load_data(file))
    calls = {name: [] for name in ["rf_probabilities", "gb_probabilities", "logistic_probabilities"]}

    # Give each row and model a known score to catch mixed-up stacking inputs.
    def probabilities(name, offset):
        def predict(X_fit, y_fit, X_new):
            assert set(X_fit.index).isdisjoint(X_new.index)
            assert set(X_fit.index).isdisjoint(val.index)
            calls[name].append(set(X_new.index))
            return X_new.index.to_numpy() % 7 / 10 + offset
        return predict

    for name, offset in zip(calls, [0, 0.1, 0.2]):
        monkeypatch.setattr(baselines, name, probabilities(name, offset))

    class Combiner:
        def __init__(self, **kwargs):
            pass

        def fit(self, scores, y):
            expected = np.column_stack([train.index.to_numpy() % 7 / 10 + k for k in [0, 0.1, 0.2]])
            np.testing.assert_allclose(scores, expected)
            np.testing.assert_array_equal(y, (train["G3"] < 10).astype(int))

        def predict_proba(self, scores):
            expected = np.column_stack([val.index.to_numpy() % 7 / 10 + k for k in [0, 0.1, 0.2]])
            np.testing.assert_allclose(scores, expected)
            return np.tile([0.25, 0.75], (len(scores), 1))

    monkeypatch.setattr(baselines, "LogisticRegression", Combiner)
    probs = baselines.stacking_probabilities(train, (train["G3"] < 10).astype(int), val)
    np.testing.assert_array_equal(probs, np.full(len(val), 0.75))
    for held_sets in calls.values():
        assert len(held_sets) == baselines.INNER_FOLDS + 1
        assert set.union(*held_sets[:-1]) == set(train.index)
        assert sum(map(len, held_sets[:-1])) == len(train)
        assert held_sets[-1] == set(val.index)


def test_stacking_predictions_do_not_use_validation_labels():
    train, val = baselines.holdout_split(load_data(file).iloc[:100])
    y = (train["G3"] < 10).astype(int)
    first = baselines.stacking_probabilities(train, y, val)
    changed = val.copy()
    changed["G3"] = 0
    second = baselines.stacking_probabilities(train, y, changed)
    np.testing.assert_allclose(first, second)
    assert first.shape == (len(val),)
    assert np.isfinite(first).all() and ((first >= 0) & (first <= 1)).all()


def test_online_updates_use_each_training_row_once_and_freeze_preprocessing(monkeypatch):
    train, val = baselines.holdout_split(load_data(file))
    initial_indices = np.array_split(
        np.random.default_rng(baselines.SEED).permutation(len(train)), baselines.ONLINE_BATCHES
    )[0]
    initial_rows = set(train.iloc[initial_indices].index)
    preprocess = baselines.preprocess_train_val
    partial_fit = baselines.SGDClassifier.partial_fit
    batches, models, preprocessing_rows = [], [], []

    def record_preprocess(base, new):
        preprocessing_rows.append(set(base.index))
        assert set(base.index) == initial_rows
        return preprocess(base, new)

    # Catch repeated training rows or a new model being created for each batch.
    def record_update(model, X, y, **kwargs):
        assert set(X.index).isdisjoint(val.index)
        np.testing.assert_array_equal(y, (train.loc[X.index, "G3"] < 10).astype(int))
        models.append(model)
        batches.append(set(X.index))
        return partial_fit(model, X, y, **kwargs)

    monkeypatch.setattr(baselines, "preprocess_train_val", record_preprocess)
    monkeypatch.setattr(baselines.SGDClassifier, "partial_fit", record_update)
    history = baselines.online_probabilities(train, val)
    assert len(history) == len(batches) == baselines.ONLINE_BATCHES
    assert len({id(model) for model in models}) == 1
    assert len(preprocessing_rows) == 2
    assert batches[0] == initial_rows
    assert set.union(*batches) == set(train.index)
    assert sum(map(len, batches)) == len(train)
    assert [seen for seen, _ in history] == np.cumsum([len(batch) for batch in batches]).tolist()
    for _, probs in history:
        assert probs.shape == (len(val),)
        assert np.isfinite(probs).all() and ((probs >= 0) & (probs <= 1)).all()


def test_online_initial_predictions_ignore_future_rows_and_validation_labels():
    train, val = baselines.holdout_split(load_data(file))
    history = baselines.online_probabilities(train, val)
    repeat = baselines.online_probabilities(train, val)
    for first, second in zip(history, repeat):
        np.testing.assert_array_equal(first[1], second[1])

    batches = np.array_split(
        np.random.default_rng(baselines.SEED).permutation(len(train)), baselines.ONLINE_BATCHES
    )
    # Changing future rows and validation labels must not change the initial model.
    changed_train, changed_val = train.copy(), val.copy()
    future_rows = train.iloc[np.concatenate(batches[1:])].index
    changed_train.loc[future_rows, "G3"] = 0
    changed_train.loc[future_rows, "absences"] = 10000
    changed_train.loc[future_rows, "Mjob"] = "future-job"
    changed_val["G3"] = 0
    changed = baselines.online_probabilities(changed_train, changed_val)
    np.testing.assert_array_equal(history[0][1], changed[0][1])
    labels_only = baselines.online_probabilities(train, changed_val)
    for first, second in zip(history, labels_only):
        np.testing.assert_array_equal(first[1], second[1])


def test_online_learning_rejects_empty_batches():
    df = load_data(file)
    with pytest.raises(ValueError, match="five training rows"):
        baselines.online_probabilities(df.iloc[:4], df.iloc[4:])


def test_online_learning_handles_one_class_in_initial_batch():
    train = pd.DataFrame({"age": np.arange(10) + 15, "G3": [15] * 10})
    history = baselines.online_probabilities(train, train.iloc[:2])
    assert len(history) == baselines.ONLINE_BATCHES
    assert all(np.isfinite(probs).all() for _, probs in history)
