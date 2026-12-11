"""Train FastText word vectors on Short Jokes + the HaHackathon train jokes, and save the HaHackathon words.

Usage (from the repo folder):
    python data/fasttext/make_vectors.py
Only joke text is used (no labels). FastText builds each vector from pieces of the word,
so it also gives vectors for misspelled and masked words. Re-running gives slightly
different vectors, because gensim's training is not exactly repeatable.
"""
import re

import pandas as pd
from gensim.models import FastText


def get_words(text: str) -> list[str]:
    """Return the lowercased words of text (same as get_words in semantic_comedy/features.py)."""
    words = []
    for word in re.findall(r"[a-z0-9*']+", text.lower()):
        word = re.sub(r"'s$", "", word).strip("'")
        if re.search(r"[a-z0-9]", word):
            words.append(word)
    return words


shortjokes = pd.read_csv("data/shortjokes.csv")["Joke"]
train = pd.read_csv("data/hahackathon/hahackathon_train.csv")["text"]
sentences = [get_words(text) for text in list(shortjokes) + list(train)]
model = FastText(sentences, vector_size=100, window=5, min_count=2, sg=1, epochs=5, workers=4, seed=42)

texts = pd.read_csv("data/hahackathon/hahackathon_gold_all_10k.csv")["text"]
joke_words = sorted({word for text in texts for word in get_words(text)})
with open("data/fasttext/fasttext.shortjokes.100d.hahackathon.txt", "w", encoding="utf8") as out:
    for word in joke_words:
        out.write(word + " " + " ".join(f"{x:.5f}" for x in model.wv[word]) + "\n")
