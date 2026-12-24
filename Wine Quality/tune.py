"""Tune Random Forest and XGBoost, then score each once on unseen wines.

Run:  python tune.py    (takes a few minutes)
"""

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from xgboost import XGBRegressor

from wine import load_data, split_features

SEARCHES = {
    "Random Forest": (
        RandomForestRegressor(random_state=42),
        {
            "n_estimators": [100, 200, 400],
            "max_depth": [None, 10, 20],
            "max_features": [0.3, 0.5, 0.7, 1.0],
            "min_samples_leaf": [1, 2, 4, 8],
        },
    ),
    "XGBoost": (
        XGBRegressor(random_state=42),
        {
            "n_estimators": [50, 100, 200, 400],
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "max_depth": [3, 5, 7, 9],
            "subsample": [0.5, 0.7, 0.85, 1.0],
        },
    ),
}


def tune():
    X, y = split_features(load_data())
    # The test set is held back from the search and used once at the end.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    for name, (model, options) in SEARCHES.items():
        search = RandomizedSearchCV(
            model, options, n_iter=40, cv=5,
            scoring="neg_mean_absolute_error", n_jobs=-1, random_state=42,
        )
        search.fit(X_train, y_train)
        predictions = search.predict(X_test)
        print(f"{name}: {search.best_params_}")
        print(f"  Cross-validation MAE: {-search.best_score_:.3f}")
        print(f"  Test MAE: {mean_absolute_error(y_test, predictions):.3f}")
        print(f"  Test R2:  {r2_score(y_test, predictions):.3f}\n")


if __name__ == "__main__":
    tune()
