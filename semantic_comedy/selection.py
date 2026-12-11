"""Choosing each model's recipe (dev jokes, rating, markers) on held-out train only."""
from dataclasses import replace
from functools import cache

import pandas as pd
import torch
from joblib import Parallel, delayed

from semantic_comedy.config import N_JOBS, ORIGINAL, Recipe
from semantic_comedy.progress import progress_bar
from semantic_comedy.scoring import f1
from semantic_comedy.systems import (DecisionTreeModel, FinalRule, GroupWordRule, NaiveBayesModel, OffenseClassifier,
                                     split_train)

# The parts each model can use, tried in this order. Rules and the tree only have counts, so only more jokes.
COMPONENTS = {
    "group words": ["dev"],
    "final rule": ["dev"],
    "decision tree": ["dev"],
    "Naive Bayes": ["dev", "markers"],
    "attention + FastText": ["dev", "rating", "markers"],
    "HateBERT": ["dev", "rating", "markers"],
}
CPU_MODELS = [kind for kind in COMPONENTS if kind != "HateBERT"]


@cache
def fasttext_vectors():
    """Return the FastText vectors, loaded once per process."""
    from semantic_comedy.attention import FastTextVectors
    return FastTextVectors()


def make_system(kind: str, recipe: Recipe) -> OffenseClassifier:
    """Return an untrained system of this kind that follows the recipe."""
    if kind == "group words":
        return GroupWordRule()
    if kind == "final rule":
        return FinalRule()
    if kind == "decision tree":
        return DecisionTreeModel()
    if kind == "Naive Bayes":
        return NaiveBayesModel(recipe)
    if kind == "attention + FastText":
        from semantic_comedy.attention import AttentionModel
        return AttentionModel(fasttext_vectors(), recipe)
    from semantic_comedy.transformer import HateBERTModel
    return HateBERTModel(recipe)


def heldout_f1(kind: str, recipe: Recipe, train: pd.DataFrame, dev: pd.DataFrame) -> float:
    """Return the F1 on the held-out 10% of train, after learning from the other 90% (+ dev if the recipe says so).
    The networks use the same 10% to choose their best epoch, so their score comes from fit()."""
    dev = dev if recipe.dev else None
    system = make_system(kind, recipe)
    if kind == "HateBERT":
        return system.fit_or_load(train, dev).heldout_f1
    if kind == "attention + FastText":
        return system.fit(train, dev, show_progress=False).heldout_f1
    learn, held_out = split_train(train, dev)
    return f1(held_out["offensive"], system.fit(learn).predict(held_out))


def choose_recipe(kind: str, train: pd.DataFrame, dev: pd.DataFrame) -> tuple[Recipe, list[dict]]:
    """Add each part in turn and keep it only if the held-out F1 goes up. Return the recipe and every step tried."""
    recipe, best = ORIGINAL, heldout_f1(kind, ORIGINAL, train, dev)
    steps = [{"model": kind, "tried": "original", "held-out F1": round(best, 3), "kept": True}]
    for part in COMPONENTS[kind]:
        candidate = replace(recipe, **{part: True})
        score = heldout_f1(kind, candidate, train, dev)
        steps.append({"model": kind, "tried": f"+ {part}", "held-out F1": round(score, 3), "kept": score > best})
        if score > best:
            recipe, best = candidate, score
    return recipe, steps


def choose_in_worker(kind: str, train: pd.DataFrame, dev: pd.DataFrame) -> tuple[Recipe, list[dict]]:
    """Run choose_recipe in a parallel worker, with 2 CPU threads so the workers share the cores."""
    torch.set_num_threads(2)   # checked: the results are the same as with all threads
    return choose_recipe(kind, train, dev)


def choose_all(train: pd.DataFrame, dev: pd.DataFrame) -> tuple[dict[str, Recipe], pd.DataFrame]:
    """Choose every model's recipe: the CPU models in parallel, then HateBERT on the GPU."""
    jobs = (delayed(choose_in_worker)(kind, train, dev) for kind in CPU_MODELS)
    finished = Parallel(n_jobs=N_JOBS, return_as="generator")(jobs)   # results arrive in order
    with progress_bar() as progress:
        description = "choosing recipes for the CPU models"
        results = list(progress.track(finished, total=len(CPU_MODELS), description=description))
    print("  HateBERT (one fine-tuning per step, on the GPU):")
    results.append(choose_recipe("HateBERT", train, dev))
    recipes = {kind: recipe for kind, (recipe, _) in zip(COMPONENTS, results)}
    steps = pd.DataFrame([step for _, kind_steps in results for step in kind_steps])
    return recipes, steps
