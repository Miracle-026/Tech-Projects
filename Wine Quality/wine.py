"""Compare regression models that predict red wine quality from lab measurements.

Run:  python wine.py          (print the results table)
      python wine.py --eda    (also show the charts)
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RepeatedKFold, cross_validate
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

DATA_PATH = Path(__file__).parent / "data" / "winequality-red.csv"

MODELS = {
    "Baseline (always predict median)": DummyRegressor(strategy="median"),
    "Decision Tree": DecisionTreeRegressor(max_leaf_nodes=25, random_state=0),
    "Random Forest": RandomForestRegressor(random_state=42),
    "XGBoost": XGBRegressor(
        n_estimators=250, learning_rate=0.05, max_depth=7, subsample=0.8, random_state=42
    ),
}


def load_data(drop_duplicates=True):
    """Load the red wine data.

    240 of the 1,599 rows are exact copies. If a wine is in both the training and
    validation sets, the model is tested on an answer it has already seen.
    """
    wine = pd.read_csv(DATA_PATH)
    return wine.drop_duplicates().reset_index(drop=True) if drop_duplicates else wine


def split_features(wine):
    return wine.drop(columns="quality"), wine["quality"]


def compare_models(wine):
    """Score every model on the same 15 folds (5-fold cross-validation, 3 times)."""
    X, y = split_features(wine)
    folds = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    rows = []
    for name, model in MODELS.items():
        scores = cross_validate(
            model, X, y, cv=folds, scoring=("neg_mean_absolute_error", "r2"), n_jobs=-1
        )
        mae = -scores["test_neg_mean_absolute_error"]
        rows.append(
            {"Model": name, "MAE": mae.mean(), "MAE std": mae.std(), "R2": scores["test_r2"].mean()}
        )
    return pd.DataFrame(rows).set_index("Model").round(3)


def show_charts(wine):
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.countplot(data=wine, x="quality")
    plt.title("Number of Wines per Quality Score")
    plt.figure(figsize=(12, 8))
    sns.heatmap(wine.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Matrix of Wine Features")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eda", action="store_true", help="show the charts")
    args = parser.parse_args()

    print("With duplicate rows (scores look better than they should):")
    print(compare_models(load_data(drop_duplicates=False)), "\n")
    print("Duplicates removed (the scores to trust):")
    print(compare_models(load_data()))

    if args.eda:
        show_charts(load_data())
