# Hyperparameter search results

The decision tree and Naive Bayes tried every combination of the settings below with `GridSearchCV`: 5-fold cross-validation on the 4,932 train jokes, scored by F1. The test jokes were not used. The best settings are hard-coded in `semantic_comedy/config.py`. The search code was in the original notebook, which is no longer in this repo.

Run of 2026-12-06. CV F1 = mean F1 over the 5 folds (± standard deviation). Some settings tie at 3 decimals; GridSearchCV keeps the first one tried with the highest exact score.

## decision tree on features

Best: `{'max_depth': 2, 'min_samples_leaf': 1}`, CV F1 0.647

| settings | CV F1 |
|---|---|
| max_depth=2, min_samples_leaf=1 | 0.647 ± 0.007 |
| max_depth=2, min_samples_leaf=5 | 0.647 ± 0.007 |
| max_depth=2, min_samples_leaf=20 | 0.647 ± 0.007 |
| max_depth=2, min_samples_leaf=50 | 0.647 ± 0.007 |
| max_depth=3, min_samples_leaf=50 | 0.647 ± 0.007 |
| max_depth=8, min_samples_leaf=50 | 0.646 ± 0.008 |
| max_depth=4, min_samples_leaf=50 | 0.645 ± 0.007 |
| max_depth=3, min_samples_leaf=20 | 0.644 ± 0.008 |
| max_depth=3, min_samples_leaf=1 | 0.643 ± 0.009 |
| max_depth=3, min_samples_leaf=5 | 0.643 ± 0.009 |
| max_depth=4, min_samples_leaf=20 | 0.643 ± 0.008 |
| max_depth=4, min_samples_leaf=1 | 0.643 ± 0.007 |
| max_depth=4, min_samples_leaf=5 | 0.643 ± 0.007 |
| max_depth=8, min_samples_leaf=20 | 0.642 ± 0.005 |
| max_depth=5, min_samples_leaf=1 | 0.642 ± 0.008 |
| max_depth=5, min_samples_leaf=5 | 0.641 ± 0.008 |
| max_depth=6, min_samples_leaf=50 | 0.640 ± 0.011 |
| max_depth=5, min_samples_leaf=50 | 0.639 ± 0.008 |
| max_depth=8, min_samples_leaf=5 | 0.639 ± 0.010 |
| max_depth=6, min_samples_leaf=20 | 0.639 ± 0.003 |
| max_depth=5, min_samples_leaf=20 | 0.639 ± 0.003 |
| max_depth=6, min_samples_leaf=5 | 0.636 ± 0.005 |
| max_depth=6, min_samples_leaf=1 | 0.636 ± 0.002 |
| max_depth=8, min_samples_leaf=1 | 0.633 ± 0.008 |

## Naive Bayes on words

Best: `{'countvectorizer__min_df': 2, 'countvectorizer__ngram_range': (1, 1), 'multinomialnb__alpha': 0.5}`, CV F1 0.679

| settings | CV F1 |
|---|---|
| min_df=2, ngram_range=(1, 1), alpha=0.5 | 0.679 ± 0.026 |
| min_df=1, ngram_range=(1, 1), alpha=0.1 | 0.678 ± 0.034 |
| min_df=3, ngram_range=(1, 1), alpha=0.5 | 0.676 ± 0.021 |
| min_df=3, ngram_range=(1, 1), alpha=1.0 | 0.669 ± 0.025 |
| min_df=2, ngram_range=(1, 1), alpha=1.0 | 0.668 ± 0.027 |
| min_df=3, ngram_range=(1, 1), alpha=0.1 | 0.667 ± 0.028 |
| min_df=1, ngram_range=(1, 1), alpha=0.5 | 0.666 ± 0.035 |
| min_df=2, ngram_range=(1, 1), alpha=0.1 | 0.666 ± 0.029 |
| min_df=3, ngram_range=(1, 2), alpha=0.5 | 0.660 ± 0.023 |
| min_df=1, ngram_range=(1, 2), alpha=0.1 | 0.659 ± 0.036 |
| min_df=3, ngram_range=(1, 2), alpha=0.1 | 0.657 ± 0.024 |
| min_df=3, ngram_range=(1, 2), alpha=1.0 | 0.654 ± 0.021 |
| min_df=2, ngram_range=(1, 2), alpha=0.5 | 0.653 ± 0.026 |
| min_df=2, ngram_range=(1, 2), alpha=1.0 | 0.650 ± 0.018 |
| min_df=1, ngram_range=(1, 1), alpha=1.0 | 0.650 ± 0.035 |
| min_df=2, ngram_range=(1, 2), alpha=0.1 | 0.649 ± 0.025 |
| min_df=1, ngram_range=(1, 2), alpha=0.5 | 0.646 ± 0.039 |
| min_df=1, ngram_range=(1, 2), alpha=1.0 | 0.585 ± 0.029 |

## Neural network (attention + FastText)

The network is not a scikit-learn model, so it was searched differently. Each setting was trained once on 90% of train (up to 15 epochs, keeping the epoch with the best held-out F1), then scored on the other 10% (493 jokes). These F1s are less precise than the 5-fold CV scores above.

Attention + FastText. "freeze" means the FastText vectors are kept fixed instead of updated during training. Best: `hidden_size=32, learning_rate=0.001, freeze=True`, held-out F1 0.732.

| hidden_size | learning_rate | freeze | held-out F1 |
|---|---|---|---|
| 32 | 0.001 | True | 0.732 |
| 32 | 0.001 | False | 0.688 |
| 32 | 0.003 | True | 0.677 |
| 32 | 0.003 | False | 0.653 |
| 64 | 0.001 | True | 0.635 |
| 64 | 0.001 | False | 0.660 |
| 64 | 0.003 | True | 0.659 |
| 64 | 0.003 | False | 0.647 |

The FastText vectors were trained with gensim on Short Jokes + the train text (100 dimensions, skip-gram, window 5, 5 epochs). The code uses a saved copy (`data/fasttext/`), because re-training gives slightly different vectors. With the saved copy, the best setting also scores 0.732 on the held-out 10%.

## Transformer (HateBERT)

HateBERT (`GroNLP/hateBERT`) was fine-tuned on the same 90% of train and scored on the same held-out 10% as the attention network. Each learning rate was trained for 4 epochs (batch size 32, AdamW, up to 128 word pieces per joke), keeping the epoch with the best held-out F1. Best: `learning_rate=3e-5`, held-out F1 0.812.

| learning_rate | held-out F1 |
|---|---|
| 2e-5 | 0.808 |
| 3e-5 | 0.812 |
| 5e-5 | 0.798 |

GPU training is not exactly repeatable: a repeated run can differ by about 0.002 at a given epoch. The code saves the trained model to `cache/hatebert_finetuned/` and loads it on later runs, so its results stay the same.

## Self-training with Short Jokes (tried and dropped)

We tried training on Short Jokes labeled by the fine-tuned HateBERT, and dropped it because we prefer human labels to machine labels.

## Improving each model with human data (recipe search)

Each model tried three additions, one at a time, in this order: the 632 human-rated HaHackathon dev jokes, learning the 0-5 mean offense rating instead of yes/no, and the markers `xxprof` / `xxgroup` before our curse words and group words. An addition was kept only if the F1 on the held-out 10% of train went up (the held-out jokes are the same for every recipe; dev jokes are only ever added to the 90%). The test jokes were not used.

| model | tried | held-out F1 | kept |
|---|---|---|---|
| group words | original | 0.617 | yes |
| group words | + dev | 0.617 | no |
| final rule | original | 0.632 | yes |
| final rule | + dev | 0.632 | no |
| decision tree | original | 0.632 | yes |
| decision tree | + dev | 0.632 | no |
| Naive Bayes | original | 0.681 | yes |
| Naive Bayes | + dev | 0.685 | yes |
| Naive Bayes | + markers | 0.709 | yes |
| attention + FastText | original | 0.732 | yes |
| attention + FastText | + dev | 0.736 | yes |
| attention + FastText | + rating | 0.756 | yes |
| attention + FastText | + markers | 0.775 | yes |
| HateBERT | original | 0.812 | yes |
| HateBERT | + dev | 0.818 | yes |
| HateBERT | + rating | 0.831 | yes |
| HateBERT | + markers | 0.814 | no |

We also tried continuing HateBERT's pretraining on the raw Short Jokes text (no labels; one pass over 228,760 jokes, Gururangan et al. 2020). Added to dev + rating, it scored 0.810 on the held-out 10%, below 0.831 without it, so we removed it from the project.
