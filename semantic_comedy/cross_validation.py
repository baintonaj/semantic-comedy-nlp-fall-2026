"""5-fold cross-validation over every human-rated joke, to compare each model's original and improved recipe
on 10 times as many jokes as the test set."""
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from semantic_comedy.config import CACHE, CV_FOLDS, GPU_JOBS, N_JOBS, SEED, Recipe
from semantic_comedy.progress import progress_bar
from semantic_comedy.scoring import f1, mcnemar, paired_f1_change
from semantic_comedy.selection import CPU_MODELS, make_system

CV_CACHE = CACHE / "cv"   # each system's out-of-fold flags: joke ids and True/False only


def fold_flags(kind: str, recipe: Recipe, learn: pd.DataFrame, held_out: pd.DataFrame) -> np.ndarray:
    """Train one system on 4 folds and return its flags for the 5th. Without the dev option, the dev jokes are
    left out of training, so "original" learns from the same kind of data as before."""
    if not kind.startswith("HateBERT"):
        torch.set_num_threads(2)   # several folds run at once on the CPU (checked: same results)
    if not recipe.dev:
        learn = learn[learn["part"] != "dev"]
    system = make_system(kind, recipe)
    if kind == "attention + FastText" or kind.startswith("HateBERT"):
        system.fit(learn, show_progress=False)   # its own 10% of the 4 folds picks the best epoch
    else:
        system.fit(learn)
    return system.predict(held_out)


class CrossValidation:
    """Splits the rated jokes into 5 folds (same share offensive in each) and collects out-of-fold flags."""

    def __init__(self, rated: pd.DataFrame) -> None:
        self.rated = rated
        folds = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED).split(rated, rated["offensive"])
        self.folds = [(rated.iloc[learn], rated.iloc[held_out]) for learn, held_out in folds]
        assert sorted(np.concatenate([held_out.index for _, held_out in self.folds])) == list(rated.index)

    def flags(self, kind: str, recipe: Recipe) -> np.ndarray:
        """Return the system's out-of-fold flags for every rated joke, from the cache if they are there."""
        path = CV_CACHE / f"{kind} {recipe.label()}.csv".replace(" ", "_")
        if path.exists():
            saved = pd.read_csv(path)
            assert (saved["id"].to_numpy() == self.rated["id"].to_numpy()).all()
            return saved["flag"].to_numpy()
        n_jobs = GPU_JOBS if kind.startswith("HateBERT") else N_JOBS
        jobs = (delayed(fold_flags)(kind, recipe, learn, held_out) for learn, held_out in self.folds)
        finished = Parallel(n_jobs=n_jobs, return_as="generator")(jobs)   # results arrive as folds finish
        with progress_bar() as progress:   # the spinner and clock keep moving while a slow fold trains
            per_fold = list(progress.track(finished, total=CV_FOLDS, description=f"{kind}, {recipe.label()} (folds)"))
        flags = np.zeros(len(self.rated), dtype=bool)
        for (_, held_out), fold in zip(self.folds, per_fold):
            flags[self.rated.index.get_indexer(held_out.index)] = fold
        CV_CACHE.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": self.rated["id"], "flag": flags}).to_csv(path, index=False)
        return flags

    def compare(self, recipes: dict[str, Recipe], original: Recipe) -> pd.DataFrame:
        """Return, per model, the cross-validated F1 of the original and improved recipes and the paired tests."""
        gold = self.rated["offensive"].to_numpy()
        rows = []
        order = CPU_MODELS + [kind for kind in recipes if kind not in CPU_MODELS]
        for kind in order:
            before, after = self.flags(kind, original), self.flags(kind, recipes[kind])
            rows.append({"model": kind, "recipe": recipes[kind].label(), "F1 original": f1(gold, before),
                         "F1 improved": f1(gold, after), **paired_f1_change(gold, before, after),
                         **mcnemar(gold, before, after)})
        return pd.DataFrame(rows).set_index("model").round(3)

