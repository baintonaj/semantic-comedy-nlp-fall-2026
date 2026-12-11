"""The jokes: HaHackathon train, dev and test (human-rated) and Short Jokes (unrated)."""
import re

import pandas as pd

from semantic_comedy.config import HAHACKATHON, OFFENSE_CUTOFF, SHORTJOKES
from semantic_comedy.features import WordFeatures


def simplify(text: str) -> str:
    """Return text lowercased with everything but letters and digits removed."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def jokes_only(texts: pd.DataFrame) -> pd.DataFrame:
    """Return only the humor texts, with a True/False "offensive" column."""
    jokes = texts[texts["is_humor"] == 1].copy()
    jokes["offensive"] = jokes["offense_rating"] >= OFFENSE_CUTOFF
    return jokes.reset_index(drop=True)


class JokeData:
    """Loads the joke collections and counts their features."""

    def __init__(self) -> None:
        rated = pd.read_csv(HAHACKATHON / "hahackathon_gold_all_10k.csv")
        train_ids = pd.read_csv(HAHACKATHON / "hahackathon_train.csv")["id"]
        test_ids = pd.read_csv(HAHACKATHON / "hahackathon_test.csv")["id"]
        self.train = jokes_only(pd.read_csv(HAHACKATHON / "hahackathon_train.csv"))
        self.test = jokes_only(rated[rated["id"].isin(test_ids)])   # the test file has no ratings
        # The dev jokes: rated by the same people, but in neither train nor test.
        self.dev = jokes_only(rated[~rated["id"].isin(train_ids) & ~rated["id"].isin(test_ids)])
        self.shortjokes = pd.read_csv(SHORTJOKES).rename(columns={"Joke": "text"})

        shortjokes_texts = set(self.shortjokes["text"].map(simplify))
        self.test["in_shortjokes"] = self.test["text"].map(simplify).isin(shortjokes_texts)
        assert len(self.train) == 4932 and len(self.test) == 615
        assert not set(self.dev["text"].map(simplify)) & set(self.test["text"].map(simplify))

    def add_features(self, words: WordFeatures) -> None:
        """Add the 7 word-count features to every joke, and a copy of each rated joke with our words marked."""
        self.train = words.add_to(self.train, "train")
        self.dev = words.add_to(self.dev, "dev")
        self.test = words.add_to(self.test, "test")
        self.shortjokes = words.add_to(self.shortjokes, "Short Jokes")
        for jokes in [self.train, self.dev, self.test]:
            jokes["marked"] = jokes["text"].map(words.mark)

    def rated(self) -> pd.DataFrame:
        """Return every human-rated joke (train + dev + test), for cross-validation."""
        return pd.concat([self.train.assign(part="train"), self.dev.assign(part="dev"),
                          self.test.drop(columns="in_shortjokes").assign(part="test")], ignore_index=True)

    def sizes(self) -> pd.DataFrame:
        """Return how many jokes each collection has, and the share rated offensive."""
        test = self.test
        return pd.DataFrame({
            "jokes": [len(self.train), len(self.dev), len(test), test["in_shortjokes"].sum(), len(self.shortjokes)],
            "% offensive": [100 * self.train["offensive"].mean(), 100 * self.dev["offensive"].mean(),
                            100 * test["offensive"].mean(), 100 * test.loc[test["in_shortjokes"], "offensive"].mean(),
                            None],
        }, index=["train", "dev", "test", "test jokes also in Short Jokes", "Short Jokes"]).round(1)
