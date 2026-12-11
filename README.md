# The Semantics of Comedy

**Andy Bainton · NLP Fall 2026**

Can a joke's words alone tell us whether it's offensive? This project builds a word-only offensiveness label for jokes from two sources:

- **PrOf** curse words and slurs (Nozza & Hovy, 2023). PrOf's own `obfuscate_string` algorithm is used as the detector.
- **HaHackathon group words**: all 76 words from Table 1 of Meaney et al. (2021).

A joke is labeled offensive if it has a curse word or a group word. The labels are checked against HaHackathon's human offense ratings. The project then compares these rules with four trained models: a decision tree on the same features and Naive Bayes on all the words (scikit-learn), a PyTorch attention network that reads the words in order, using FastText vectors we trained on Short Jokes, and HateBERT, a transformer fine-tuned on the train jokes. Then every model is improved using only human data and our word lists: the 632 human-rated HaHackathon dev jokes, the 0-5 offense rating instead of yes/no, and markers before our curse and group words. Each part is kept only if it helps on held-out train jokes, and the original and improved versions are compared with 5-fold cross-validation over all 6,179 rated jokes.

Run it with `python main.py` (or `make run`): plain Python in the `semantic_comedy/` package, with step-by-step messages and progress bars.

## Layout

```
semantic-comedy-nlp-fall-2026/
├── main.py                       # runs everything: python main.py
├── semantic_comedy/              # the code, one module per part
│   ├── config.py                 # settings and file locations
│   ├── data.py                   # JokeData: loads the jokes
│   ├── features.py               # WordFeatures: PrOf curse words and group words
│   ├── systems.py                # the baseline, the rules, the decision tree and Naive Bayes
│   ├── attention.py              # FastTextVectors, AttentionNetwork, AttentionModel
│   ├── transformer.py            # HateBERTModel
│   ├── selection.py              # choosing each model's recipe on held-out train
│   ├── cross_validation.py       # CrossValidation: original vs. improved over all rated jokes
│   ├── scoring.py                # precision, recall, F1, 95% range
│   ├── progress.py               # the shared progress display (rich)
│   └── report.py                 # Report: every table and chart in results/
├── data/
│   ├── hahackathon/              # hahackathon_{train,test,gold_all_10k}.csv
│   ├── fasttext/                 # FastText vectors we trained on Short Jokes (+ script)
│   ├── hatebert/                 # HateBERT download script; model/ is not in git
│   ├── prof/                     # PrOf code: profanity_obfuscation.py (MIT license)
│   └── shortjokes.csv            # Kaggle Short Jokes (231k jokes)
├── resources/
│   ├── prof_table.tsv            # PrOf word table (where PrOf's code expects it)
│   └── target_keywords.csv       # HaHackathon Table 1 group words
├── LICENSE
├── Makefile                      # make all / setup / download / run / retrain
├── requirements.txt              # exact package versions
├── results/                      # tables (.csv), figures (.png), summary.md
└── cache/                        # made on the first run: trained HateBERT models, cross-validation flags (not in git; delete to redo)
```

## Data sources

All the data is copied into `data/` so the code runs straight from a clone. Original sources:

- HaHackathon (SemEval-2021 Task 7): https://smash.inf.ed.ac.uk/resources/
- PrOf: https://github.com/dnozza/profanity-obfuscation
- Short Jokes: https://www.kaggle.com/abhinavmoudgil95/short-jokes

## Run

Needs Python 3.13. `requirements.txt` pins the exact package versions used to make `results/`.

```bash
make setup      # make .venv and install the packages
make download   # HateBERT, once
make run        # python main.py
```

Or `make all` to do all three in order.

`make` alone lists every command, including `make retrain`.

The first run takes about 30 minutes on an Apple GPU: it fine-tunes HateBERT about 14 times (recipe choice and cross-validation). It saves those in `cache/`, so later runs take a few minutes. CPU work runs in parallel on every core (joblib; works on macOS, Windows and Linux); it was checked to give exactly the same results as running one job at a time. GPU training is not exactly repeatable, so delete `cache/` only if you want to retrain. For the same reason, a fresh clone's HateBERT numbers (and the recipe it picks) can differ a little from the committed `results/`, which come from our saved models; every other number comes out exactly the same.

## Note on the keyword list

The HaHackathon organizers never released their keyword list, so `resources/target_keywords.csv` copies the 76 words from Table 1 of their paper. The paper hides 8 words with `*`. The `word` column holds the plain word, and the `printed` column shows how the paper printed it. Six of the hidden words are in PrOf; `d*ke` and `r*tard` are not.

## Content warning

The data contains offensive jokes. The code counts offensive words but never prints a joke's text; individual jokes are referred to only by their HaHackathon `id`.
