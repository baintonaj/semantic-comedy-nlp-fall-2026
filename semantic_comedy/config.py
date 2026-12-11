"""Settings and file locations shared by every part of the project."""
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

SEED = 42
OFFENSE_CUTOFF = 1.0   # offensive = mean rating of at least 1 (out of 5)

# Inputs (only read, never changed)
HAHACKATHON = Path("data/hahackathon")
SHORTJOKES = Path("data/shortjokes.csv")
FASTTEXT = Path("data/fasttext/fasttext.shortjokes.100d.hahackathon.txt")
HATEBERT = Path("data/hatebert/model")
PROF_TABLE = Path("resources/prof_table.tsv")
GROUP_WORDS = Path("resources/target_keywords.csv")

# Outputs
RESULTS = Path("results")
CACHE = Path("cache")   # trained HateBERT models and cross-validation flags, so later runs skip the slow work

# The GPU, if there is one: NVIDIA (Windows, Linux) or Apple; otherwise the CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# Settings chosen on train only, never on test: the tree and Naive Bayes by a GridSearchCV over depth / min_df,
# alpha (5-fold F1); attention and HateBERT by the best F1 on the held-out 10% of train.
TREE_DEPTH = 2
NAIVE_BAYES_MIN_DF, NAIVE_BAYES_ALPHA = 2, 0.5
ATTENTION_HIDDEN, ATTENTION_LEARNING_RATE, ATTENTION_EPOCHS = 32, 0.001, 15
HATEBERT_LEARNING_RATE, HATEBERT_EPOCHS = 3e-5, 4
CV_FOLDS = 5
N_JOBS = -1     # CPU jobs run in parallel on every core (joblib)
GPU_JOBS = 1    # HateBERT runs one at a time: the single Apple GPU is the limit


@dataclass(frozen=True)
class Recipe:
    """What a trained model learns from. Every part uses human ratings or our word lists only."""
    dev: bool = False          # also train on the HaHackathon dev jokes (human-rated, unused before)
    rating: bool = False       # learn the 0-5 mean offense rating, not just offensive yes/no
    markers: bool = False      # put xxprof / xxgroup before our curse words and group words

    def label(self) -> str:
        """Return a short name, e.g. "dev+rating" ("original" if nothing is added)."""
        parts = [name for name, on in asdict(self).items() if on]
        return "+".join(parts) or "original"


ORIGINAL = Recipe()
