#This is to get the optimal leaf nodes for Decision Tree Regressor to prevent overfitting

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, accuracy_score, r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

def load_data():
    base_dir = os.path.dirname(__file__)
    file_path = os.path.join(base_dir, 'data', 'winequality-red.csv')
    return pd.read_csv(file_path)

# Load and prepare data
wine_data = load_data()
X = wine_data.drop('quality', axis=1)
y = wine_data['quality']
X_train, X_val, y_train, y_val = train_test_split(X, y, random_state=0)

# --- Experimentation Functions (Commented out previous experiments) ---


def get_dtr_mae(max_leaf_nodes, X_train, X_val, y_train, y_val):
    model = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, random_state=0)
    model.fit(X_train, y_train)
    preds_val = model.predict(X_val)
    mae = mean_absolute_error(y_val, preds_val)
    acc_score = accuracy_score(y_val, np.round(preds_val))
    r2_val = r2_score(y_val, preds_val)
    cv_score = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    return mae, acc_score, r2_val, cv_score

for max_leaf_nodes in [5, 25, 50, 100, 250, 500, 1000, 2000, 5000, 10000]:
    my_mae, my_acc, my_r2, my_cv = get_dtr_mae(max_leaf_nodes, X_train, X_val, y_train, y_val)
    print(f"Max leaf nodes: {max_leaf_nodes} \t MAE: {my_mae:.4f} \t Accuracy: {my_acc:.4f} \t R2 Score: {my_r2:.4f} \t CV Score: {my_cv.mean():.4f}")




def get_rfr_mae(n_estimators, max_leaf_nodes, max_features, max_depth, max_samples, X_train, X_val, y_train, y_val):
    model = RandomForestRegressor(n_estimators=n_estimators,
                                  max_leaf_nodes=max_leaf_nodes,
                                  max_features=max_features,
                                  max_depth=max_depth,
                                  max_samples=max_samples,
                                  random_state=0)
    model.fit(X_train, y_train)
    preds_val = model.predict(X_val)
    mae = mean_absolute_error(y_val, preds_val)
    acc_score = accuracy_score(y_val, np.round(preds_val))
    r2_val = r2_score(y_val, preds_val)
    return mae, acc_score, r2_val

for n_estimators in [50, 100, 200]:
    for max_leaf_nodes in [25, 50, 100]:
        for max_features in [5, 7, 9]:
            for max_depth in [10, 20, None]:
                for max_samples in [0.5, 0.75, None]:
                    my_mae, my_acc, my_r2 = get_rfr_mae(n_estimators, max_leaf_nodes, max_features, max_depth, max_samples, X_train, X_val, y_train, y_val)
                    print(f"n_estimators: {n_estimators} \t max_leaf_nodes: {max_leaf_nodes} \t max_features: {max_features} \t max_depth: {max_depth} \t max_samples: {max_samples} \t MAE: {my_mae:.4f} \t Accuracy: {my_acc:.4f} \t R2 Score: {my_r2:.4f}")



def get_xgb_mae(n_estimators, learning_rate, n_jobs, X_train, X_val, y_train, y_val):       #early_stopping_rounds
    model = XGBRegressor(n_estimators=n_estimators, learning_rate=learning_rate, n_jobs=n_jobs, random_state=0)
    model.fit(X_train, y_train)
    preds_val = model.predict(X_val)
    mae = mean_absolute_error(y_val, preds_val)
    r2_val = r2_score(y_val, preds_val)
    cv_score = cross_val_score(model, X_train, y_train, scoring='r2')
    return mae, r2_val, cv_score

for n_estimators in [25, 50, 100, 150, 200, 250]:
    for learning_rate in [0.01, 0.03, 0.05, 0.1, 0.3, 0.5]:
        for n_jobs in [1, 2, 4, 8]:
            my_mae, my_r2, my_cv = get_xgb_mae(n_estimators, learning_rate, n_jobs, X_train, X_val, y_train, y_val)
            print(f"n_estimators: {n_estimators} \t learning_rate: {learning_rate} \t n_jobs: {n_jobs} \t MAE: {my_mae:.4f} \t R2 Score: {my_r2:.4f} \t CV Score: {my_cv.mean():.4f}")




if __name__ == "__main__":
    # Hyperparameter Tuning for XGBoost
    param_grid = {
        'n_estimators': [25, 50, 100, 150, 200, 250],
        'learning_rate': [0.01, 0.03, 0.05, 0.1, 0.3, 0.5],
        'max_depth': [3, 5, 7, 9],
        'subsample': [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
    }

    print("Starting Randomized Search...")
    random_search = RandomizedSearchCV( 
        estimator=XGBRegressor(random_state=42), param_distributions=param_grid, n_iter=50, cv=5, 
        scoring='neg_mean_absolute_error', n_jobs=1, random_state=42
    )

    random_search.fit(X_train, y_train)
    print(f"Best parameters: {random_search.best_params_}")
    print(f"Best CV Score: {-random_search.best_score_}")