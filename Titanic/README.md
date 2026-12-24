# Titanic Survival Prediction

My entry for Kaggle's beginner competition, [Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic): predict which passengers survived.

**Result:** Random Forest predicts survival with **83.4% accuracy** in cross-validation.

| Model | Accuracy |
|---|---|
| Baseline (all women survive, all men die) | 78.7% |
| Logistic Regression | 79.2% |
| **Random Forest** | **83.4%** |

Scores are averages over 5-fold cross-validation, repeated 3 times. They aren't Kaggle leaderboard scores.

## What I learned

- **Compare with a simple rule first.** Sex alone gives 78.7%, so the model's real contribution is about 5 points.
- **Fill in missing values instead of dropping rows.** My first version dropped 179 of 891 passengers. Now the gaps are filled inside a pipeline, using values learned only from the training folds.
- **Sex matters most, then ticket class.** Shuffling sex costs the model 19 points of accuracy on unseen passengers. Shuffling class costs 8.

![Survival rate by ticket class](Graphs/Pclass%20vs%20Survived.png)

## Run it

```bash
pip install -r requirements.txt
python titanic.py    # compare models and write submission.csv
python eda.py        # redraw the charts in Graphs/
```

To run the tests: `pip install pytest`, then `pytest`.

My original planning notes are in [about.txt](about.txt).
