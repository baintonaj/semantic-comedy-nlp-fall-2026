"""The baseline, the word-count rules from Update 2, and the two scikit-learn models."""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from semantic_comedy.config import NAIVE_BAYES_ALPHA, NAIVE_BAYES_MIN_DF, ORIGINAL, SEED, TREE_DEPTH, Recipe
from semantic_comedy.features import FEATURES
from semantic_comedy.scoring import f1

COUNT_THRESHOLDS = [1.0, 2.0, 3.0, 4.0, 5.0]


class OffenseClassifier(ABC):
    """Anything that can flag jokes as offensive (True) or not (False)."""

    name: str

    @abstractmethod
    def predict(self, jokes: pd.DataFrame) -> np.ndarray:
        """Return one True/False flag per joke."""


def split_train(train: pd.DataFrame, dev: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (jokes to learn from, held-out jokes): 90% / 10% of train, with any dev jokes added to the 90%.
    The held-out 10% always comes from train, so every recipe is scored on the same jokes."""
    learn, held_out = train_test_split(train, test_size=0.1, stratify=train["offensive"], random_state=SEED)
    return with_dev(learn, dev), held_out


def with_dev(train: pd.DataFrame, dev: pd.DataFrame | None) -> pd.DataFrame:
    """Return train, plus the dev jokes if there are any."""
    return train if dev is None else pd.concat([train, dev], ignore_index=True)


class Baseline(OffenseClassifier):
    """Flags every joke."""

    name = "baseline (every joke)"

    def predict(self, jokes: pd.DataFrame) -> np.ndarray:
        """Return True for every joke."""
        return np.ones(len(jokes), dtype=bool)


class CurseWordRule(OffenseClassifier):
    """Flags a joke with any PrOf word form (prof_ext > 0)."""

    name = "curse words"

    def predict(self, jokes: pd.DataFrame) -> np.ndarray:
        """Return True where the joke has a curse word."""
        return (jokes["prof_ext"] > 0).to_numpy()


class GroupWordRule(OffenseClassifier):
    """Flags a joke with at least `threshold` group words; the threshold is chosen on train."""

    name = "group words"

    def __init__(self) -> None:
        self.threshold = COUNT_THRESHOLDS[0]

    def flag(self, jokes: pd.DataFrame, threshold: float) -> pd.Series:
        """Return True where the joke has at least `threshold` group words."""
        return jokes["target_words"] >= threshold

    def fit(self, train: pd.DataFrame, dev: pd.DataFrame | None = None) -> "GroupWordRule":
        """Choose the threshold with the best F1 on train (+ dev); max keeps the first (smallest) on ties."""
        train = with_dev(train, dev)
        self.threshold = max(COUNT_THRESHOLDS, key=lambda t: f1(train["offensive"], self.flag(train, t)))
        return self

    def predict(self, jokes: pd.DataFrame) -> np.ndarray:
        """Return True where the joke has enough group words."""
        return self.flag(jokes, self.threshold).to_numpy()


class FinalRule(GroupWordRule):
    """The Update 2 rule: offensive if the joke has a curse word or enough group words."""

    name = "final rule"

    def flag(self, jokes: pd.DataFrame, threshold: float) -> pd.Series:
        """Return True where the joke has a curse word or at least `threshold` group words."""
        return (jokes["prof_ext"] > 0) | (jokes["target_words"] >= threshold)


class DecisionTreeModel(OffenseClassifier):
    """A small decision tree on the 7 word-count features."""

    name = "decision tree"

    def __init__(self) -> None:
        # class_weight="balanced" makes offensive and non-offensive jokes count equally.
        self.tree = DecisionTreeClassifier(max_depth=TREE_DEPTH, class_weight="balanced", random_state=SEED)

    def fit(self, train: pd.DataFrame, dev: pd.DataFrame | None = None) -> "DecisionTreeModel":
        """Learn the yes/no questions from the train (+ dev) jokes."""
        train = with_dev(train, dev)
        self.tree.fit(train[FEATURES], train["offensive"])
        return self

    def predict(self, jokes: pd.DataFrame) -> np.ndarray:
        """Return the tree's flags."""
        return self.tree.predict(jokes[FEATURES])


class NaiveBayesModel(OffenseClassifier):
    """Naive Bayes on word counts: learns from every word, ignoring word order."""

    def __init__(self, recipe: Recipe = ORIGINAL, name: str = "Naive Bayes") -> None:
        self.name = name
        self.text = "marked" if recipe.markers else "text"   # the marked copy has xxprof / xxgroup added
        self.pipeline = make_pipeline(CountVectorizer(min_df=NAIVE_BAYES_MIN_DF), MultinomialNB(alpha=NAIVE_BAYES_ALPHA))

    def fit(self, train: pd.DataFrame, dev: pd.DataFrame | None = None) -> "NaiveBayesModel":
        """Learn how often each word appears in offensive and other jokes."""
        train = with_dev(train, dev)
        self.pipeline.fit(train[self.text], train["offensive"])
        return self

    def predict(self, jokes: pd.DataFrame) -> np.ndarray:
        """Return the model's flags."""
        return self.pipeline.predict(jokes[self.text])
