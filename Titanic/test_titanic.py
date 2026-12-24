import pandas as pd

from titanic import FOLDER, get_models, make_submission


def test_submission_has_a_valid_answer_for_every_passenger():
    train = pd.read_csv(FOLDER / "train.csv")
    test = pd.read_csv(FOLDER / "test.csv")
    # The test set has missing ages and fares, which must be filled, not dropped.
    assert test[["Age", "Fare"]].isna().any().all()

    for model in get_models().values():
        submission = make_submission(model, train, test)
        assert list(submission.columns) == ["PassengerId", "Survived"]
        assert submission["PassengerId"].equals(test["PassengerId"])
        assert set(submission["Survived"]) == {0, 1}
