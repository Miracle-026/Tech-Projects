# Wine Quality Prediction Project

## Overview
This project explores machine learning techniques to predict the quality of red wine based on physicochemical properties. It involves data preprocessing, exploratory data analysis (EDA), model training, and hyperparameter optimization to achieve the best predictive performance.

## Dataset
The project uses the **Wine Quality Data Set** (Red Wine) provided by Cortez et al. (2009).
*   **Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/wine+quality)
*   **Records**: 1599 instances
*   **Features**: 11 physicochemical inputs (e.g., fixed acidity, volatile acidity, alcohol).
*   **Target**: Quality score (0-10).

## Project Structure

### 1. `wine.py`
This is the main analysis script.
*   **Data Loading**: Imports the dataset.
*   **EDA**: Contains logic (currently commented) to visualize quality distribution and feature correlations.
*   **Preprocessing**: Splits data into training and validation sets.
*   **Modeling**: Implements baseline regression models including:
    *   Decision Tree Regressor
    *   Random Forest Regressor
    *   XGBoost Regressor
*   **Evaluation**: Calculates MAE, R2 Score, and Cross-Validation scores to benchmark models.

### 2. `test.py`
This script focuses on model optimization.
*   **Hyperparameter Tuning**: Contains functions and loops to test various hyperparameter configurations.
*   **Search Strategies**: Utilizes `GridSearchCV` and `RandomizedSearchCV` to find optimal model parameters.
*   **Focus**: Primarily targets the optimization of the XGBoost Regressor.

## Key Results

Based on the experimental logs within the code:

### Baseline Model Performance
| Model | MAE | R2 Score |
|-------|-----|----------|
| **Decision Tree** | ~0.5010 | ~0.3254 |
| **Random Forest** | ~0.4224 | ~0.5390 |
| **XGBoost** | ~0.4071 | ~0.5237 |

### Optimization
The **XGBoost Regressor** showed the most promise. Through `RandomizedSearchCV`, the following optimal hyperparameters were identified:
*   `n_estimators`: 250
*   `learning_rate`: 0.05
*   `max_depth`: 9
*   `subsample`: 0.7

## Dependencies
*   Python 3.x
*   pandas
*   numpy
*   matplotlib
*   seaborn
*   scikit-learn
*   xgboost

## Usage
1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
2.  Run `wine.py` to see baseline model outputs: `python wine.py`
3.  Run `test.py` to perform hyperparameter tuning experiments: `python test.py`
