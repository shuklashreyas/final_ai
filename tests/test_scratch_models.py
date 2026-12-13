from pathlib import Path

import numpy as np
import pytest

from student_project import DecisionTree, RandomForest, load_data, preprocess_data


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
    ([[0], [1], [2]], [0, 1, 1], 0, 1),
])
def test_tree_fit_stops_with_majority_leaf(X, y, depth, label):
    assert DecisionTree(max_depth=depth).fit(X, y).tree == label


def test_tree_predict_learns_interactions_and_respects_depth():
    X, y = [[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 0]
    shallow = DecisionTree(max_depth=1).fit(X, y)
    deep = DecisionTree(max_depth=2).fit(X, y)
    np.testing.assert_array_equal(shallow.predict(X), [0, 0, 0, 0])
    np.testing.assert_array_equal(deep.predict(X), y)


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
