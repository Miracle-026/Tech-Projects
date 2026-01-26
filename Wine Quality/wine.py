#Import libraries
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import cross_val_score

def load_data():
    # Use relative path for portability
    base_dir = os.path.dirname(__file__)
    file_path = os.path.join(base_dir, 'data', 'winequality-red.csv')
    return pd.read_csv(file_path)

def perform_eda(wine_red):
    """Performs Exploratory Data Analysis."""
    # Check for missing values
    cols_msg_val = [col for col in wine_red.columns if wine_red[col].isnull().any()]
    print("Columns with missing values:", cols_msg_val)

    # Group wine quality
    n_high_quality = wine_red[wine_red['quality'] >= 7].shape[0]
    n_medium_quality = wine_red[(wine_red['quality'] >= 4) & (wine_red['quality'] <= 6)].shape[0]
    n_low_quality = wine_red[wine_red['quality'] <= 3].shape[0]
    
    print(f"High Quality: {n_high_quality}, Medium: {n_medium_quality}, Low: {n_low_quality}")

    # Visualization
    sns.set_style("whitegrid")
    plt.figure(figsize=(11, 5))
    sns.barplot(x=['High Quality (7-10)', 'Medium Quality (4-6)', 'Low Quality (0-3)'],
                y=[n_high_quality, n_medium_quality, n_low_quality],
                palette='viridis')
    plt.title('Distribution of Wine Quality Classes')
    plt.show()

    # Correlation Matrix
    corr_mat = wine_red.corr()
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap='coolwarm')
    plt.show()

def train_baseline_models(X_train, X_val, y_train, y_val):
    """Trains and evaluates baseline regression models."""
    
    # Decision Tree Regressor
    dtr_model = DecisionTreeRegressor(max_leaf_nodes=25, random_state=0)
    dtr_model.fit(X_train, y_train)
    dtr_preds = dtr_model.predict(X_val)
    dtr_mae = mean_absolute_error(y_val, dtr_preds)
    dtr_r2 = r2_score(y_val, dtr_preds)
    print(f"------Decision Tree Regressor------")
    print(f"MAE: {dtr_mae:.4f}, R2 Score: {dtr_r2:.4f}")

    # Random Forest Regressor
    rfr_model = RandomForestRegressor(random_state=42)
    rfr_model.fit(X_train, y_train)
    rfr_preds = rfr_model.predict(X_val)
    rfr_mae = mean_absolute_error(y_val, rfr_preds)
    rfr_r2 = r2_score(y_val, rfr_preds)
    print(f"------Random Forest Regressor------")
    print(f"MAE: {rfr_mae:.4f}, R2 Score: {rfr_r2:.4f}")

    # XGBoost Regressor
    xgbmodel = XGBRegressor(n_estimators=250, learning_rate=0.05, max_depth=7, subsample=0.8, random_state=42)
    xgbmodel.fit(X_train, y_train)
    xgb_preds = xgbmodel.predict(X_val)
    xgb_mae = mean_absolute_error(y_val, xgb_preds)
    xgb_r2 = r2_score(y_val, xgb_preds)
    print(f"------XGBoost Regressor------")
    print(f"MAE: {xgb_mae:.4f}, R2 Score: {xgb_r2:.4f}")

if __name__ == "__main__":
    # Load Data
    wine_red = load_data()
    
    # EDA
    perform_eda(wine_red)

    # Preprocessing
    X = wine_red.drop('quality', axis=1)
    y = wine_red['quality']
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # Modeling
    train_baseline_models(X_train, X_val, y_train, y_val)
