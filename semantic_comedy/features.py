"""The 7 word-count features: PrOf curse words and HaHackathon group words."""
import re
from itertools import pairwise
from typing import TypedDict

import pandas as pd

from data.prof.profanity_obfuscation import Prof
from semantic_comedy.config import GROUP_WORDS, PROF_TABLE
from semantic_comedy.progress import console, progress_bar

SEPARATOR = "\x00"   # not a letter, so PrOf treats it like the start or end of a joke
ENDINGS = ["", "s", "es", "ed", "ing"]


class Features(TypedDict):
    # What WordFeatures.of returns for one joke.
    explicit_prof: int
    masked_prof: int
    prof_count: int
    n_tokens: int
    prof_norm: float
    prof_ext: int
    target_words: int


FEATURES = list(Features.__annotations__)   # the 7 feature names, in order


def get_words(text: str) -> list[str]:
    """Return the lowercased words of text, keeping * so masked words stay whole."""
    words = []
    for word in re.findall(r"[a-z0-9*']+", text.lower()):
        word = re.sub(r"'s$", "", word).strip("'")
        if re.search(r"[a-z0-9]", word):
            words.append(word)
    return words


def count_phrases(words: list[str], phrases: set[str], allow_plural: bool = False) -> int:
    """Return how many neighboring word pairs form one of the two-word phrases."""
    count = 0
    for first, second in pairwise(words):
        pair = first + " " + second
        if pair in phrases or (allow_plural and pair.removesuffix("s") in phrases):
            count += 1
    return count


def is_masked(word: str) -> bool:
    """Return True for a word hidden with asterisks, e.g. b*tch or f***."""
    return re.search(r"[a-z]\*+[a-z]|[a-z]\*\*", word) is not None


class WordFeatures:
    """Counts PrOf curse words and HaHackathon group words in jokes."""

    def __init__(self) -> None:
        self.prof = Prof()   # the PrOf authors' code, unchanged
        prof_table = pd.read_csv(PROF_TABLE, sep="\t")
        prof_words = set(prof_table.loc[prof_table["language"] == "EN", "profanity"].str.lower())
        self.prof_phrases = {w for w in prof_words if " " in w}
        self.prof_single_words = prof_words - self.prof_phrases
        self.prof_words = prof_words
        self.prof_forms = {w + ending for w in self.prof_single_words for ending in ENDINGS}

        self.group_words = pd.read_csv(GROUP_WORDS, dtype=str)
        self.group_phrases = {w for w in self.group_words["word"] if " " in w}
        self.group_single_words = set(self.group_words["word"]) - self.group_phrases

        assert len(prof_words) == 42 and len(self.group_words) == 76
        # count_phrases only looks at word pairs, so every phrase must be two words long.
        assert all(len(p.split()) == 2 for p in self.prof_phrases | self.group_phrases)

    def hide_all(self, texts: list[str]) -> list[str]:
        """Return every text after PrOf's obfuscate_string, running PrOf once on just the texts it could change."""
        to_hide = [text for text in texts if any(word in text for word in self.prof_words)]
        assert not any(SEPARATOR in text for text in to_hide)
        hidden = self.prof.obfuscate_string(SEPARATOR.join(to_hide), "EN").split(SEPARATOR)
        assert len(hidden) == len(to_hide)
        hidden_by_text = dict(zip(to_hide, hidden))
        return [hidden_by_text.get(text, text) for text in texts]

    def fits_a_prof_form(self, masked_word: str) -> bool:
        """Return True if the masked word matches a PrOf word form, with * as one letter."""
        pattern = re.compile(re.escape(masked_word).replace(r"\*", "."))   # each * stands for one letter
        return any(pattern.fullmatch(form) for form in self.prof_forms)

    def count_prof_ext(self, words: list[str]) -> int:
        """Return the number of PrOf word forms in the joke, written out or masked."""
        count = sum(self.is_prof_form(word) for word in words)
        return count + count_phrases(words, self.prof_phrases)

    def is_prof_form(self, word: str) -> bool:
        """Return True if the word is a PrOf word form, written out or masked."""
        return word in self.prof_forms or (is_masked(word) and self.fits_a_prof_form(word))

    def is_group_word(self, word: str) -> bool:
        """Return True if the word is a Table 1 group word (plural -s/-es allowed)."""
        singles = self.group_single_words
        return word in singles or word.removesuffix("s") in singles or word.removesuffix("es") in singles

    def count_target_words(self, words: list[str]) -> int:
        """Return the number of Table 1 group words in the joke (plural -s/-es allowed)."""
        count = sum(self.is_group_word(w) for w in words)
        return count + count_phrases(words, self.group_phrases, allow_plural=True)

    def mark(self, text: str) -> str:
        """Return the text with "xxprof" before each curse word and "xxgroup" before each group word,
        so a model is told directly which words our rule looks at."""
        matches = list(re.finditer(r"[a-z0-9*']+", text, flags=re.IGNORECASE))
        words = [re.sub(r"'s$", "", m.group().lower()).strip("'") for m in matches]
        tags = ["xxprof" if self.is_prof_form(w) else "xxgroup" if self.is_group_word(w) else "" for w in words]
        for i, pair in enumerate(f"{a} {b}" for a, b in pairwise(words)):   # two-word phrases
            if pair in self.prof_phrases:
                tags[i] = "xxprof"
            elif not tags[i] and (pair in self.group_phrases or pair.removesuffix("s") in self.group_phrases):
                tags[i] = "xxgroup"
        pieces, last = [], 0
        for match, tag in zip(matches, tags):
            if tag:
                pieces += [text[last:match.start()], tag, " "]
                last = match.start()
        return "".join(pieces) + text[last:]

    def of(self, text: str, hidden_text: str) -> Features:
        """Return the 7 features of one joke, given its text before and after PrOf."""
        words = get_words(text)
        explicit = 0
        if hidden_text != text:
            hidden_words = get_words(hidden_text)
            assert len(words) == len(hidden_words)
            explicit = sum(old != new for old, new in zip(words, hidden_words))   # words PrOf hid
        masked = sum(is_masked(w) for w in words)
        return Features(
            explicit_prof=explicit,
            masked_prof=masked,
            prof_count=explicit + masked,
            n_tokens=len(words),
            prof_norm=(explicit + masked) / max(len(words), 1),
            prof_ext=self.count_prof_ext(words),
            target_words=self.count_target_words(words),
        )

    def add_to(self, jokes: pd.DataFrame, name: str) -> pd.DataFrame:
        """Return the jokes with one new column per feature."""
        texts = [text.lower() for text in jokes["text"]]   # PrOf is case-sensitive
        with console.status(f"PrOf finding curse words ({name})"):
            hidden_texts = self.hide_all(texts)
        with progress_bar() as progress:
            rows = [self.of(text, hidden) for text, hidden in
                    progress.track(zip(texts, hidden_texts), total=len(texts), description=f"counting words ({name})")]
        return pd.concat([jokes, pd.DataFrame(rows, index=jokes.index)], axis=1)
