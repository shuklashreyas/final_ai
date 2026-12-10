import numpy as np
import pandas as pd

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
