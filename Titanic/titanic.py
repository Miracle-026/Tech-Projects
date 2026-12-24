"""Predict which Titanic passengers survived (Kaggle's beginner competition).

Run:  python titanic.py    (prints model scores and writes submission.csv)
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FOLDER = Path(__file__).parent
NUMERIC = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CATEGORICAL = ["Sex", "Embarked"]
FEATURES = NUMERIC + CATEGORICAL


def build_pipeline(model):
    """Fill gaps, encode text, then fit the model.

    Inside a pipeline, medians are learned from the training folds only, so nothing
    leaks from the validation fold. It also means no passenger has to be dropped.
    """
    prepare = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        (
            make_pipeline(
                SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
            ),
            CATEGORICAL,
        ),
    )
    return make_pipeline(prepare, model)


def get_models():
    return {
        "Logistic Regression": build_pipeline(LogisticRegression(max_iter=1000)),
        "Random Forest": build_pipeline(
            RandomForestClassifier(n_estimators=100, max_leaf_nodes=50, random_state=42)
        ),
    }


def compare_models(train):
    """Average accuracy over 5-fold cross-validation, repeated 3 times."""
    X, y = train[FEATURES], train["Survived"]
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    scores = {"Baseline (all women survive)": ((X["Sex"] == "female") == y).mean()}
    for name, model in get_models().items():
        scores[name] = cross_val_score(model, X, y, cv=folds, n_jobs=-1).mean()
    return pd.Series(scores, name="Accuracy").round(3)


def feature_importance(model, train):
    """How much accuracy drops on unseen passengers when one feature is shuffled."""
    X_train, X_val, y_train, y_val = train_test_split(
        train[FEATURES], train["Survived"], test_size=0.25,
        stratify=train["Survived"], random_state=42,
    )
    model.fit(X_train, y_train)
    result = permutation_importance(model, X_val, y_val, n_repeats=30, random_state=42)
    drops = pd.Series(result.importances_mean, index=FEATURES, name="Accuracy drop")
    return drops.sort_values(ascending=False).round(3)


def make_submission(model, train, test):
    model.fit(train[FEATURES], train["Survived"])
    return pd.DataFrame(
        {"PassengerId": test["PassengerId"], "Survived": model.predict(test[FEATURES])}
    )


if __name__ == "__main__":
    train = pd.read_csv(FOLDER / "train.csv")
    test = pd.read_csv(FOLDER / "test.csv")

    print(compare_models(train).to_string(), "\n")
    model = get_models()["Random Forest"]
    print(feature_importance(model, train).to_string())
    make_submission(model, train, test).to_csv(FOLDER / "submission.csv", index=False)
    print("\nWrote submission.csv")
