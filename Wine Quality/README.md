# Red Wine Quality Prediction

Can lab measurements such as acidity and alcohol predict the score a wine taster would give?

**Result:** Random Forest and XGBoost are both off by about **0.50 points** on average, compared with 0.67 for always guessing the median score.

## The data leak

The dataset has 1,599 rows, but **240 are exact copies**. With a random split, the same wine can land in both the training and validation sets, so the model is partly tested on answers it has already seen.

My first version missed this and reported an error of 0.407, with XGBoost as the winner. Here is the same comparison with and without the copies:

| Model | MAE with duplicates | MAE without duplicates | R² without duplicates |
|---|---|---|---|
| Baseline (always predict median) | 0.658 | 0.673 | -0.213 |
| Decision Tree | 0.515 | 0.537 | 0.273 |
| Random Forest | 0.418 | **0.495** | **0.381** |
| XGBoost | 0.399 | 0.499 | 0.358 |

MAE is the average size of the error in quality points, so lower is better. Scores are averages over 5-fold cross-validation, repeated 3 times.

- **The error was understated.** Removing the copies raises XGBoost's error by 25%.
- **There's no clear winner.** The 0.004 gap between the top two is much smaller than the variation between folds (about 0.02).
- **Tuning barely helped.** After 40 random-search trials each, both models scored about 0.47 on a held-out test set and 0.50 in cross-validation.

The dataset doesn't say whether the copies are errors or different wines with identical measurements. Removing them is the cautious choice.

## Run it

```bash
pip install -r requirements.txt
python wine.py          # compare the models
python wine.py --eda    # also show the charts
python tune.py          # tune the best two (about a minute)
```

To run the tests: `pip install pytest`, then `pytest`.

## Data

[Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality), UCI Machine Learning Repository (Cortez et al., 2009).
