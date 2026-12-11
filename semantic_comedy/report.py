"""Every table (.csv) and chart (.png) in results/. Nothing here prints or saves the text of a joke."""
import io

import matplotlib

matplotlib.use("Agg")   # draw charts to files, without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import plot_tree

from semantic_comedy.config import GROUP_WORDS, OFFENSE_CUTOFF, RESULTS
from semantic_comedy.data import JokeData
from semantic_comedy.features import FEATURES
from semantic_comedy.progress import console, progress_bar
from semantic_comedy.scoring import bootstrap_ci, mcnemar, paired_f1_change, score
from semantic_comedy.systems import DecisionTreeModel, FinalRule, GroupWordRule, OffenseClassifier

IMPROVED = " (improved)"   # added to a model's name for its improved recipe
IMPLIED_SYSTEMS = ["final rule", "decision tree", "Naive Bayes", "attention + FastText", "HateBERT"]


def save_chart(ax: Axes, name: str) -> None:
    """Save the chart the axes belong to in results/ and close it."""
    ax.figure.savefig(RESULTS / name, bbox_inches="tight")
    plt.close(ax.figure)


class Report:
    """Scores every system on the test jokes and writes the tables and charts."""

    def __init__(self, data: JokeData, systems: list[OffenseClassifier]) -> None:
        self.data = data
        self.systems = {system.name: system for system in systems}
        self.results = pd.DataFrame()
        RESULTS.mkdir(exist_ok=True)

    def predict_all(self, jokes: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return every system's True/False flags for the jokes."""
        return {name: np.asarray(system.predict(jokes), dtype=bool) for name, system in self.systems.items()}

    def data_charts(self) -> None:
        """Save the first-look charts of the train jokes."""
        train = self.data.train
        for log_scale, name in [(False, "fig_offense_ratings.png"), (True, "fig_offense_ratings_log.png")]:
            _, ax = plt.subplots()
            title = "Mean offense rating of the train jokes" + (" (log scale)" if log_scale else "")
            train["offense_rating"].plot.hist(bins=25, logy=log_scale, title=title, ax=ax)
            ax.axvline(OFFENSE_CUTOFF, color="black", linestyle="--")
            ax.set_xlabel("mean offense rating (0 to 5)")
            if log_scale:
                ax.set_ylabel("Frequency (log scale)")
            save_chart(ax, name)

        share = pd.DataFrame({
            "PrOf word form": train.groupby(train["prof_ext"] > 0)["offensive"].mean(),
            "group word": train.groupby(train["target_words"] > 0)["offensive"].mean(),
        }).rename(index={False: "no", True: "yes"})
        ax = (100 * share).plot.bar(rot=0, title="% of train jokes that are offensive")
        ax.set_xlabel("joke contains the word")
        save_chart(ax, "fig_offensive_by_word.png")

        lengths = pd.DataFrame({"not offensive": train.loc[~train["offensive"], "n_tokens"],
                                "offensive": train.loc[train["offensive"], "n_tokens"]})
        ax = lengths.plot.hist(bins=30, alpha=0.5, title="Joke length (train)")
        ax.set_xlabel("number of words")
        save_chart(ax, "fig_joke_length.png")

    def train_tables(self, group_rule: GroupWordRule, final_rule: FinalRule) -> None:
        """Save the tables about the data and the rule thresholds (counts and settings, no joke text)."""
        train = self.data.train
        words = pd.read_csv(GROUP_WORDS, dtype=str)
        words.groupby("category").size().to_frame("words").T.to_csv(RESULTS / "group_words_per_category.csv",
                                                                    index=False)
        self.data.sizes().to_csv(RESULTS / "data_sizes.csv")
        info = io.StringIO()
        train.info(buf=info)
        (RESULTS / "train_info.txt").write_text(info.getvalue())
        train.describe().round(2).to_csv(RESULTS / "train_describe.csv")
        train.groupby("offensive")[FEATURES].mean().round(3).to_csv(RESULTS / "feature_means_by_class.csv")
        pd.Series({"group words alone": group_rule.threshold, "group words in final rule": final_rule.threshold}
                  ).to_frame("threshold").to_csv(RESULTS / "thresholds.csv")

    @staticmethod
    def save_text(name: str, text: str) -> None:
        """Save a short text result (like a held-out F1) in results/."""
        (RESULTS / name).write_text(text + "\n")

    def test_results(self) -> pd.DataFrame:
        """Score every system on the test jokes, with the 95% range of F1, and save the table and charts."""
        test = self.data.test
        with console.status("every system flags the test jokes"):
            flags = self.predict_all(test)
        rows = []
        with progress_bar() as progress:
            for name, system_flags in progress.track(flags.items(), description="scoring on the test jokes"):
                row = score(test["offensive"], system_flags)
                row["F1 low"], row["F1 high"] = bootstrap_ci(test["offensive"], system_flags)
                rows.append(row)
        self.results = pd.DataFrame(rows, index=list(flags)).round(3)
        self.results.to_csv(RESULTS / "main_results.csv", index_label="system")

        # The chart skips improved systems that flag exactly the same jokes as the original (rules, tree)
        same = [name for name in flags if name.endswith(IMPROVED)
                and (flags[name] == flags[name.removesuffix(IMPROVED)]).all()]
        results = self.results.drop(index=same)
        errors = [[results["F1"] - results["F1 low"], results["F1 high"] - results["F1"]]]
        ax = results.plot.barh(y="F1", xerr=errors, capsize=3, xlim=(0, 1), legend=False, figsize=(5.5, 5.5),
                               fontsize=12, title="F1 on the 615 test jokes (lines: 95% range)")
        ax.invert_yaxis()
        save_chart(ax, "fig_test_f1.png")

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, name in zip(axes, ["final rule", "Naive Bayes", "attention + FastText"]):
            ConfusionMatrixDisplay.from_predictions(test["offensive"], flags[name], colorbar=False, ax=ax,
                                                    display_labels=["not offensive", "offensive"])
            ax.set_title(name)
        fig.tight_layout()
        save_chart(axes[0], "fig_confusion_matrices.png")

        truth = test["offensive"].to_numpy()
        mistakes = pd.DataFrame({
            "offensive jokes missed": {name: (truth & ~f).sum() for name, f in flags.items()},
            "false alarms": {name: (~truth & f).sum() for name, f in flags.items()},
        }).drop(["baseline (every joke)"] + [name for name in flags if name.endswith(IMPROVED)])
        mistakes.to_csv(RESULTS / "mistakes.csv", index_label="system")
        ax = mistakes.plot.barh(figsize=(5.5, 3.5), fontsize=12, title="Mistakes on the 615 test jokes (fewer is better)")
        ax.invert_yaxis()
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=11)   # below the chart
        save_chart(ax, "fig_mistakes.png")
        return self.results

    def improvements(self, steps: pd.DataFrame, cross_validation: pd.DataFrame,
                     pairs: dict[str, tuple[str, str]]) -> pd.DataFrame:
        """Save the recipe search, each model's original vs. improved test F1 with paired tests, and the
        cross-validation table and chart."""
        steps.to_csv(RESULTS / "recipe_search.csv", index=False)
        cross_validation.to_csv(RESULTS / "cross_validation.csv", index_label="model")
        gold = self.data.test["offensive"]
        flags = self.predict_all(self.data.test)
        rows = []
        for row, (before_name, after_name) in pairs.items():   # e.g. "HateBERT": ("HateBERT", "HateBERT (improved)")
            before, after = flags[before_name], flags[after_name]
            rows.append({"model": row, "recipe": cross_validation.loc[row, "recipe"],
                         "F1 original": self.results.loc[before_name, "F1"], "F1 improved": self.results.loc[after_name, "F1"],
                         **paired_f1_change(gold, before, after), **mcnemar(gold, before, after)})
        test = pd.DataFrame(rows).set_index("model").round(3)
        test.to_csv(RESULTS / "improvements_test.csv", index_label="model")

        chart = cross_validation[["F1 original", "F1 improved"]]
        ax = chart.plot.barh(xlim=(0, 1), figsize=(6, 3.5), fontsize=12,
                             title=f"F1 in cross-validation ({len(self.data.rated()):,} rated jokes)")
        ax.invert_yaxis()
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=10)   # below the chart
        save_chart(ax, "fig_cross_validation.png")
        return test

    def tree_chart(self, tree: DecisionTreeModel) -> None:
        """Save the decision tree's questions (Naive Bayes is not shown: its top words are slurs)."""
        _, ax = plt.subplots(figsize=(12, 5))
        plot_tree(tree.tree, feature_names=FEATURES, class_names=["not offensive", "offensive"], filled=True,
                  impurity=False, ax=ax)
        save_chart(ax, "fig_decision_tree.png")

    def implied_offense(self, rule: FinalRule) -> pd.DataFrame:
        """Save how each system does on offensive jokes with no curse word (the offense is implied)."""
        test = self.data.test
        offensive, not_offensive = test[test["offensive"]], test[~test["offensive"]]
        no_curse = offensive[offensive["prof_ext"] == 0]

        implied = pd.DataFrame([
            [len(no_curse), len(offensive)],
            [(no_curse["target_words"] >= rule.threshold).sum(), len(no_curse)],
            [(not_offensive["target_words"] >= rule.threshold).sum(), len(not_offensive)],
        ], index=["offensive jokes with no PrOf word", "of those, flagged by target_words",
                  "non-offensive jokes flagged by target_words"], columns=["jokes", "out of"])
        implied["%"] = (100 * implied["jokes"] / implied["out of"]).round(1)
        implied.to_csv(RESULTS / "implied_offense.csv")

        caught = pd.DataFrame(self.predict_all(no_curse))[IMPLIED_SYSTEMS].sum()
        by_system = pd.DataFrame({
            "% of no-curse offensive jokes caught": (100 * caught / len(no_curse)).round(1),
            "% of non-offensive jokes flagged":
                (100 * pd.DataFrame(self.predict_all(not_offensive))[IMPLIED_SYSTEMS].mean()).round(1),
            "missed per caught": ((len(no_curse) - caught) / caught).round(2),   # 0.25 = 1 missed for every 4 caught
        })
        by_system.to_csv(RESULTS / "implied_offense_by_system.csv", index_label="system")

        fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3), sharey=True, width_ratios=[2, 1])
        by_system.iloc[:, :2].plot.barh(ax=left, xlim=(0, 100), fontsize=12, title="Caught vs. false alarms (%)")
        left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=11)   # below the chart
        by_system["missed per caught"].plot.barh(ax=right, color="gray", fontsize=12,
                                                 title="Missed per caught (lower is better)")
        left.invert_yaxis()   # first system on top (shared by both panels)
        save_chart(left, "fig_implied_offense.png")
        return implied

    def shortjokes_word_use(self, rule: FinalRule) -> pd.DataFrame:
        """Save how often Short Jokes uses each kind of word (a rate, not an accuracy: there are no ratings)."""
        jokes = self.data.shortjokes
        word_use = pd.Series({
            "explicit PrOf word": (jokes["explicit_prof"] > 0).mean(),
            "masked word": (jokes["masked_prof"] > 0).mean(),
            "any PrOf form (prof_ext)": (jokes["prof_ext"] > 0).mean(),
            "group word": (jokes["target_words"] > 0).mean(),
            "flagged by the final rule": rule.predict(jokes).mean(),
        })
        word_use = (100 * word_use).round(2).to_frame("% of Short Jokes")
        word_use.to_csv(RESULTS / "shortjokes_word_use.csv")
        _, ax = plt.subplots()
        word_use.plot.barh(legend=False, title="% of Short Jokes", ax=ax)
        ax.invert_yaxis()
        save_chart(ax, "fig_shortjokes_word_use.png")
        return word_use

    def summary(self, implied: pd.DataFrame, cv: pd.DataFrame) -> str:
        """Save and return a short summary of the main numbers."""
        r = self.results
        no_curse_pct, caught_pct, false_alarm_pct = implied["%"]
        summary = f"""
- Final rule F1: {r.loc['final rule', 'F1']:.2f}, vs. {r.loc['baseline (every joke)', 'F1']:.2f} for flagging every joke.
- Naive Bayes, which learns from every word: {r.loc['Naive Bayes', 'F1']:.2f}.
- Attention + FastText, word vectors learned from Short Jokes: {r.loc['attention + FastText', 'F1']:.2f} (95% range {r.loc['attention + FastText', 'F1 low']:.2f} to {r.loc['attention + FastText', 'F1 high']:.2f}).
- HateBERT, a transformer pretrained on offensive Reddit comments and fine-tuned on train: {r.loc['HateBERT', 'F1']:.2f} (95% range {r.loc['HateBERT', 'F1 low']:.2f} to {r.loc['HateBERT', 'F1 high']:.2f}).
- HateBERT improved ({cv.loc['HateBERT', 'recipe']}): test F1 {r.loc['HateBERT' + IMPROVED, 'F1']:.2f}. In 5-fold cross-validation over every rated joke, F1 {cv.loc['HateBERT', 'F1 original']:.3f} -> {cv.loc['HateBERT', 'F1 improved']:.3f} (change {cv.loc['HateBERT', 'change']:+.3f}, 95% range {cv.loc['HateBERT', 'change low']:+.3f} to {cv.loc['HateBERT', 'change high']:+.3f}, p-value {cv.loc['HateBERT', 'p-value']:.3f}).
- {no_curse_pct:.0f}% of offensive jokes use no curse word. Group words flag {caught_pct:.0f}% of them, but also {false_alarm_pct:.0f}% of non-offensive jokes.
"""
        (RESULTS / "summary.md").write_text(summary)
        return summary
