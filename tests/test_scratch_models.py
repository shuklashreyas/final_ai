import numpy as np
import pytest

from student_project import DecisionTree, RandomForest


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
