"""Plot survival rate against each feature and save the charts to Graphs/.

Run:  python eda.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

FOLDER = Path(__file__).parent


def add_groups(train):
    """Turn codes and continuous values into readable groups."""
    return train.assign(
        Pclass=train["Pclass"].map({1: "1st", 2: "2nd", 3: "3rd"}),
        Embarked=train["Embarked"].map(
            {"C": "Cherbourg", "Q": "Queenstown", "S": "Southampton"}
        ),
        Age=pd.cut(
            train["Age"], [0, 12, 18, 30, 50, 80], labels=["0-12", "13-18", "19-30", "31-50", "51+"]
        ),
        Fare=pd.cut(
            train["Fare"], [0, 10, 30, 50, 100, 600], include_lowest=True,
            labels=["0-10", "10-30", "30-50", "50-100", "100+"],
        ),
    )


CHARTS = {
    "Pclass": ("Ticket class", "Pclass vs Survived.png"),
    "Sex": ("Sex", "Sex vs Survival.png"),
    "Age": ("Age (years)", "Age vs Survival.png"),
    "SibSp": ("Siblings and spouses aboard", "SibSp vs Survival.png"),
    "Parch": ("Parents and children aboard", "Parch vs Survival.png"),
    "Fare": ("Fare (pounds)", "Fare vs Survival.png"),
    "Embarked": ("Port of embarkation", "Embarked vs Survival.png"),
}


def plot_survival(train, feature, label, path):
    groups = train.groupby(feature, observed=True)["Survived"].agg(["mean", "size"])
    # Show the group size: a rate based on 5 people means very little.
    names = [f"{name}\n(n={size})" for name, size in groups["size"].items()]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, groups["mean"], color="#2a6f97")
    ax.bar_label(bars, fmt=lambda rate: f"{rate:.0%}", padding=3)
    ax.set(title=f"Survival rate by {label[0].lower() + label[1:]}", xlabel=label, ylim=(0, 1))
    ax.yaxis.set_visible(False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    train = add_groups(pd.read_csv(FOLDER / "train.csv"))
    for feature, (label, filename) in CHARTS.items():
        plot_survival(train, feature, label, FOLDER / "Graphs" / filename)
    print(f"Saved {len(CHARTS)} charts to {FOLDER / 'Graphs'}")
