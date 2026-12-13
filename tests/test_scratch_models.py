from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from student_project import (
    DecisionTree, RandomForest, load_data, preprocess_data, train_gb_pipeline,
)


#testing the split of features in random forrest
@pytest.mark.parametrize("maxFeatures", [0,100, .5, -5, "sqr", "sqtr"])
def test_validation_of_tree(maxFeatures):
    with pytest.raises(ValueError, match="maxFeatures"):
        #building the tree below with the above parameters will raise errors 
        tree = DecisionTree(maxFeatures=maxFeatures).fit([[0,3], [1,2]], [0, 1])



#trees only looking at the constant (1s) col becomes leaves.
#this tests to see if both features were sampled in the 25 iterations
def test_tree_split():
    #data
    X = [[1,2], [1,4], [1,6], [1,8]]
    #labels
    Y = [0,0,1,1]

    results = set()

    #now here we can create any amount of trees (more the better),
    # to test if the split actually worked
    for seed in range(25):
        tree = DecisionTree(max_depth=1, maxFeatures=1,randomSeedState=seed)

        tree.fit(X,Y)
        isSplit = isinstance(tree.tree, dict)
        results.add("split" if isSplit else "leaf")

    assert results == {"split", "leaf"}


def test_same_seed():
    path = Path(__file__).resolve().parents[1]/ "datasets"/"student-mat.csv"

    data = load_data(path)
    processedData = preprocess_data(data)
    X = processedData.drop(columns=['at_risk'])
    Y = processedData["at_risk"]

    f1 = RandomForest(n_estimators=5,max_depth=3, maxFeatures="sqrt", random_state=0).fit(X,Y)
    f2 = RandomForest(n_estimators=5,max_depth=3, maxFeatures="sqrt", random_state=0).fit(X,Y)

    for t1, t2 in zip(f1.trees, f2.trees):
        assert t1.tree == t2.tree


    
def test_tree_fit_selects_useful_feature():
    model = DecisionTree(max_depth=1)
    assert model.fit([[5, 0], [5, 1], [5, 2], [5, 3]], [0, 0, 1, 1]) is model
    assert model.tree["feature"] == 1
    assert model.tree["threshold"] == 1.5
    assert model.tree["left"] == 0
    assert model.tree["right"] == 1


@pytest.mark.parametrize("X,y,depth,label", [
    ([[0], [1]], [1, 1], None, 1),
    ([[1], [1], [1]], [0, 1, 1], None, 1),
    ([[0], [1], [2]], [0, 1, 1], 0, 1),
    ([[0], [0]], [1, 0], None, 0),
])
def test_tree_fit_stops_with_majority_leaf(X, y, depth, label):
    assert DecisionTree(max_depth=depth).fit(X, y).tree == label


@pytest.mark.parametrize("X,y", [
    ([], []),
    ([[], []], [0, 1]),
    ([0, 1], [0, 1]),
    ([[0], [1]], [0]),
    ([[0]], [[0]]),
    ([[np.nan]], [0]),
    ([[np.inf]], [0]),
    ([[0]], [np.nan]),
    ([[0]], [2]),
])
def test_tree_fit_rejects_invalid_data(X, y):
    with pytest.raises(ValueError):
        DecisionTree().fit(X, y)


@pytest.mark.parametrize("depth", [-1, 1.5])
def test_tree_fit_rejects_invalid_depth(depth):
    with pytest.raises(ValueError, match="max_depth"):
        DecisionTree(max_depth=depth).fit([[0], [1]], [0, 1])


def test_tree_predict_routes_unseen_rows_and_split_boundary():
    model = DecisionTree().fit([[5, 0], [5, 1], [5, 2], [5, 3]], [0, 0, 1, 1])
    np.testing.assert_array_equal(
        model.predict([[5, -1], [5, 1.5], [5, 1.6], [5, 4]]), [0, 0, 1, 1]
    )


def test_tree_predict_learns_interactions_and_respects_depth():
    X, y = [[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 0]
    shallow = DecisionTree(max_depth=1).fit(X, y)
    deep = DecisionTree(max_depth=2).fit(X, y)
    np.testing.assert_array_equal(shallow.predict(X), [0, 0, 0, 0])
    np.testing.assert_array_equal(deep.predict(X), y)


def test_tree_predict_handles_leaf_zero_empty_batch_and_refit():
    model = DecisionTree().fit([[0], [1]], [0, 0])
    np.testing.assert_array_equal(model.predict([[2]]), [0])
    assert model.predict(np.empty((0, 1))).shape == (0,)
    model.fit([[0, 0], [1, 1]], [1, 1])
    np.testing.assert_array_equal(model.predict([[2, 2]]), [1])


def test_tree_predict_requires_fit():
    with pytest.raises(ValueError, match="fitted"):
        DecisionTree().predict([[0]])


@pytest.mark.parametrize("X", [[0, 1], [[0, 1]], [[np.nan]], [[np.inf]]])
def test_tree_predict_rejects_invalid_data(X):
    model = DecisionTree().fit([[0], [1]], [0, 1])
    with pytest.raises(ValueError):
        model.predict(X)


@pytest.mark.parametrize("sample_size", [None, 5, 20])
def test_forest_fit_bootstraps_paired_rows_and_replaces_old_trees(monkeypatch, sample_size):
    X = np.arange(12).reshape(-1, 1)
    y = np.arange(12) % 2
    samples = []
    original_fit = DecisionTree.fit

    def record_fit(tree, rows, labels):
        samples.append(rows[:, 0].astype(int).copy())
        np.testing.assert_array_equal(labels, y[samples[-1]])
        return original_fit(tree, rows, labels)

    monkeypatch.setattr(DecisionTree, "fit", record_fit)
    model = RandomForest(n_estimators=3, max_depth=2, sample_size=sample_size)
    assert model.fit(X, y) is model
    assert len(model.trees) == 3
    assert len({id(tree) for tree in model.trees}) == 3
    assert all(isinstance(tree, DecisionTree) and tree.max_depth == 2 for tree in model.trees)
    assert all(len(sample) == (12 if sample_size is None else sample_size) for sample in samples)
    assert any(len(np.unique(sample)) < len(sample) for sample in samples)
    assert not np.array_equal(samples[0], samples[1])

    old_trees = model.trees[:]
    model.fit(X, y)
    assert len(model.trees) == 3
    assert all(tree not in old_trees for tree in model.trees)
    for first, repeated in zip(samples[:3], samples[3:]):
        np.testing.assert_array_equal(first, repeated)

    model.random_state = 7
    model.fit(X, y)
    assert any(not np.array_equal(a, b) for a, b in zip(samples[:3], samples[6:]))


@pytest.mark.parametrize("kwargs", [
    {"n_estimators": 0}, {"n_estimators": -1},
    {"sample_size": 0}, {"sample_size": -1}, {"sample_size": 1.5},
    {"max_depth": -1},
])
def test_forest_fit_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        RandomForest(**kwargs).fit([[0], [1]], [0, 1])


@pytest.mark.parametrize("X,y", [
    ([], []), ([[], []], [0, 1]), ([0, 1], [0, 1]),
    ([[0], [1]], [0]), ([[0]], [[0]]),
    ([[np.nan]], [0]), ([[np.inf]], [0]), ([[0]], [2]),
])
def test_forest_fit_rejects_invalid_data(X, y):
    with pytest.raises(ValueError):
        RandomForest().fit(X, y)


@pytest.mark.parametrize("labels,expected", [
    ([[0, 1], [1, 1], [0, 0]], [0, 1]),
    ([[1, 1], [0, 0]], [0, 0]),
    ([[0, 1]], [0, 1]),
    ([[1, 1], [1, 1], [0, 0]], [1, 1]),
])
def test_forest_predict_votes_per_row_with_deterministic_ties(labels, expected):
    model = RandomForest(n_estimators=len(labels))
    model.trees = [DecisionTree().fit([[0], [1]], y) for y in labels]
    np.testing.assert_array_equal(model.predict([[0], [1]]), expected)
    assert model.predict(np.empty((0, 1))).shape == (0,)


def test_forest_predict_requires_fit():
    with pytest.raises(ValueError, match="fitted"):
        RandomForest().predict([[0]])


@pytest.mark.parametrize("X", [[0, 1], [[0, 1]], [[np.nan]], [[np.inf]]])
def test_forest_predict_rejects_invalid_data(X):
    model = RandomForest(n_estimators=2).fit([[0], [1]], [0, 1])
    with pytest.raises(ValueError):
        model.predict(X)


def test_forest_end_to_end_with_dataframes_and_repeatable_predictions():
    X = pd.DataFrame({"feature": [0] * 20 + [1] * 20})
    y = pd.Series([0] * 20 + [1] * 20)
    model = RandomForest(n_estimators=5, max_depth=2).fit(X, y)
    expected = model.predict(X)
    np.testing.assert_array_equal(expected, y)
    np.testing.assert_array_equal(model.fit(X, y).predict(X), expected)
    np.testing.assert_array_equal(model.fit(X, 1 - y).predict(X), 1 - y)


@pytest.mark.parametrize("filename", ["student-mat-mini.csv", "student-mat.csv"])
def test_forest_metrics_on_bundled_datasets(filename):
    from sklearn.metrics import f1_score, roc_auc_score
    from sklearn.model_selection import train_test_split

    path = Path(__file__).resolve().parents[1] / "datasets" / filename
    # Match the public-test flow; this is not a leakage-free evaluation.
    processed = preprocess_data(load_data(path))
    Xtr, Xte, ytr, yte = train_test_split(
        processed.drop(columns="at_risk"), processed["at_risk"],
        test_size=0.3, random_state=42, stratify=processed["at_risk"],
    )
    gb = train_gb_pipeline(Xtr, ytr)
    rf = RandomForest(n_estimators=5, max_depth=4, sample_size=min(64, len(Xtr)))
    rf.fit(Xtr, ytr)
    f1_gb = f1_score(yte, gb.predict(Xte), zero_division=0)
    f1_rf = f1_score(yte, rf.predict(Xte), zero_division=0)
    rf_scores = np.mean([tree.predict(Xte) for tree in rf.trees], axis=0)
    auc_gb = roc_auc_score(yte, gb.predict_proba(Xte)[:, 1])
    auc_rf = roc_auc_score(yte, rf_scores)
    print(f"{filename}: GB F1={f1_gb:.3f} AUC={auc_gb:.3f}; RF F1={f1_rf:.3f} AUC={auc_rf:.3f}")
    assert f1_rf >= 0.30 or f1_rf >= f1_gb - 0.15
    assert auc_rf > 0.50
