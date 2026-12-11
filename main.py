"""The Semantics of Comedy: run the whole project and write every table and chart to results/.

Usage (from this folder):
    python main.py
The first run trains everything (about 1 hour on an Apple GPU). Later runs load the saved HateBERT models and
cross-validation flags from cache/ and take a few minutes. Joke text is never printed.
"""
import time

from semantic_comedy.attention import AttentionModel, FastTextVectors
from semantic_comedy.config import CACHE, DEVICE, ORIGINAL, RESULTS
from semantic_comedy.cross_validation import CrossValidation
from semantic_comedy.data import JokeData
from semantic_comedy.features import WordFeatures
from semantic_comedy.progress import console
from semantic_comedy.report import IMPROVED, Report
from semantic_comedy.selection import choose_all, make_system
from semantic_comedy.systems import Baseline, CurseWordRule, DecisionTreeModel, FinalRule, GroupWordRule, NaiveBayesModel
from semantic_comedy.transformer import HateBERTModel

STEPS = 9


def step(number: int, title: str, explanation: str) -> None:
    """Print the heading and a plain-language explanation of one step."""
    print(f"\n[{number}/{STEPS}] {title}")
    print(f"  {explanation}")


def main() -> None:
    """Run every step: load the jokes, train every system, improve them, cross-validate, score on test."""
    start = time.time()
    print("The Semantics of Comedy: can a joke's words alone tell us whether it is offensive?")
    print(f"Models run on: {DEVICE}. Joke text is never printed.")

    step(1, "Loading the jokes",
         "HaHackathon jokes were rated for offense by about 20 people each; Short Jokes has no ratings.")
    with console.status("reading the joke files"):
        data = JokeData()
    print(data.sizes().to_string())

    step(2, "Counting curse words and group words",
         "PrOf (the authors' code, unchanged) finds curse words; HaHackathon's list gives 76 group words.")
    with console.status("loading PrOf and the group words"):
        words = WordFeatures()
    data.add_features(words)
    report = Report(data, [])
    with console.status("drawing the data charts"):
        report.data_charts()
    print(f"  7 counts per joke, and a copy of each rated joke with markers before our words. Charts in {RESULTS}/.")

    step(3, "The word-count rules from Update 2",
         "Nothing is learned: a rule flags a joke with a curse word and/or enough group words.")
    with console.status("choosing the rule thresholds"):
        group_rule = GroupWordRule().fit(data.train)
        final_rule = FinalRule().fit(data.train)
        report.train_tables(group_rule, final_rule)
    print(f"  Group-word threshold chosen on train: {group_rule.threshold:.0f} (final rule: {final_rule.threshold:.0f}).")

    step(4, "Training the scikit-learn models",
         "A decision tree on the 7 counts, and Naive Bayes on every word of the joke.")
    with console.status("training the decision tree and Naive Bayes"):
        tree = DecisionTreeModel().fit(data.train)
        naive_bayes = NaiveBayesModel().fit(data.train)
    print(f"  Trained on {len(data.train):,} train jokes.")

    step(5, "Training the attention network",
         "A BiLSTM reads each joke in both directions over FastText word vectors (learned from Short Jokes). "
         "10% of train is held out to pick the best epoch.")
    with console.status("reading the FastText vectors"):
        vectors = FastTextVectors()
    attention = AttentionModel(vectors).fit(data.train)
    print(f"  Held-out F1: {attention.heldout_f1:.3f}")
    report.save_text("heldout_f1.txt", f"F1 on the held-out 10% of train: attention + FastText {attention.heldout_f1:.3f}")

    step(6, "Fine-tuning HateBERT",
         "A transformer already trained on offensive Reddit comments learns our jokes. It is saved in "
         f"{CACHE}/ because GPU training is not exactly repeatable.")
    hatebert = HateBERTModel().fit_or_load(data.train)
    print(f"  Held-out F1: {hatebert.heldout_f1:.3f}")
    report.save_text("heldout_f1_hatebert.txt", f"F1 on the held-out 10% of train: HateBERT {hatebert.heldout_f1:.3f}")

    step(7, "Improving every model with human data",
         f"Each model tries, one at a time: the {len(data.dev)} human-rated dev jokes, learning the 0-5 rating, and "
         "markers before our curse and group words. A part is kept only if the F1 on the held-out 10% of train "
         "goes up. The test jokes are not used.")
    recipes, steps = choose_all(data.train, data.dev)
    print(steps.to_string(index=False))
    improved = []
    for kind, recipe in recipes.items():
        system = make_system(kind, recipe)
        dev = data.dev if recipe.dev else None
        if kind == "HateBERT":
            system.fit_or_load(data.train, dev)
        elif kind == "attention + FastText":
            system.fit(data.train, dev)   # shows its own epoch bar
        else:
            with console.status(f"training {kind} ({recipe.label()})"):
                system.fit(data.train, dev)
        system.name = kind + IMPROVED
        improved.append(system)

    step(8, "Cross-validation over every rated joke",
         f"All {len(data.rated()):,} human-rated jokes are split into 5 parts; each model learns from 4 and is scored "
         "on the 5th, for the original and the improved recipe. This compares them on 10 times as many jokes as "
         "the test set. CPU models run in parallel; HateBERT runs on the GPU.")
    cv = CrossValidation(data.rated())
    cross_validation = cv.compare(recipes, ORIGINAL)
    print(cross_validation[["recipe", "F1 original", "F1 improved", "change", "change low", "change high",
                            "p-value"]].to_string())

    step(9, "Scoring every system on the 615 test jokes",
         "The test jokes are used once, here. The 95% range comes from 1,000 resamples of them.")
    report.systems = {s.name: s for s in [Baseline(), CurseWordRule(), group_rule, final_rule, tree, naive_bayes,
                                          attention, hatebert, *improved]}
    results = report.test_results()
    pairs = {kind: (kind, kind + IMPROVED) for kind in recipes}
    with console.status("writing the comparison tables and charts"):
        test_changes = report.improvements(steps, cross_validation, pairs)
        report.tree_chart(tree)
        implied = report.implied_offense(final_rule)
        report.shortjokes_word_use(final_rule)
    print("\n" + results[["precision", "recall", "F1", "F1 low", "F1 high"]].to_string())
    print("\nOriginal vs. improved on the test jokes:")
    print(test_changes[["recipe", "F1 original", "F1 improved", "change", "change low", "change high",
                        "p-value"]].to_string())
    print("\nSummary:" + report.summary(implied, cross_validation))
    print(f"Every table and chart is in {RESULTS}/. Done in {(time.time() - start) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
