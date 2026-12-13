import numpy as np
import pandas as pd
from functools import partial

import baselines
from student_project import load_data

file = "datasets/student-mat.csv"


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
        partial(baselines.preprocess_then_predict, baselines.selected_gb_probabilities),
        train_df, (train_df["G3"] < 10).astype(int),
    )
    assert len(selection_rows) == baselines.INNER_FOLDS
    assert selection_rows == [fit_rows for fit_rows, _ in preprocessing_calls]
    assert set.union(*(held_rows for _, held_rows in preprocessing_calls)) == set(train_df.index)
    assert len(probs) == len(train_df) and np.isfinite(probs).all()


def test_stacking_uses_all_three_models_without_training_on_held_rows(monkeypatch):
    train, val = baselines.holdout_split(load_data(file))
    calls = {name: 0 for name in ["rf_probabilities", "gb_probabilities", "logistic_probabilities"]}

    # Swap in fake models that record each call and check rows aren't scored by a model trained on them
    def fake_model(name):
        def predict(X_fit, y_fit, X_new):
            assert set(X_fit.index).isdisjoint(X_new.index)
            assert set(X_fit.index).isdisjoint(val.index)
            calls[name] += 1
            return np.full(len(X_new), 0.5)
        return predict

    for name in calls:
        monkeypatch.setattr(baselines, name, fake_model(name))

    probs = baselines.stacking_probabilities(train, (train["G3"] < 10).astype(int), val)
    assert probs.shape == (len(val),)
    # Each model runs once per inner fold plus once for the validation scores
    assert all(count == baselines.INNER_FOLDS + 1 for count in calls.values())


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


def test_online_updates_one_model_with_each_training_row_once(monkeypatch):
    train, val = baselines.holdout_split(load_data(file))
    initial_indices = np.array_split(
        np.random.default_rng(baselines.SEED).permutation(len(train)), baselines.ONLINE_BATCHES
    )[0]
    partial_fit = baselines.SGDClassifier.partial_fit
    batches, models = [], []

    # Record which rows go into each update and which model gets updated
    def record_update(model, X, y, **kwargs):
        models.append(model)
        batches.append(set(X.index))
        return partial_fit(model, X, y, **kwargs)

    monkeypatch.setattr(baselines.SGDClassifier, "partial_fit", record_update)
    history = baselines.online_probabilities(train, val)
    assert len(history) == len(batches) == baselines.ONLINE_BATCHES
    # One model is updated over time rather than retrained per batch
    assert len({id(model) for model in models}) == 1
    # Base batch first, then new batches that cover every training row exactly once
    assert batches[0] == set(train.iloc[initial_indices].index)
    assert set.union(*batches) == set(train.index)
    assert sum(map(len, batches)) == len(train)
