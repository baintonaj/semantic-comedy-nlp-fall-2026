"""Attention + FastText: a BiLSTM with attention over FastText word vectors (PyTorch)."""
import copy
import csv

import numpy as np
import pandas as pd
import torch
from torch import nn
from rich.progress import TextColumn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from semantic_comedy.config import (ATTENTION_EPOCHS, ATTENTION_HIDDEN, ATTENTION_LEARNING_RATE, FASTTEXT,
                                    OFFENSE_CUTOFF, ORIGINAL, SEED, Recipe)
from semantic_comedy.features import get_words
from semantic_comedy.progress import progress_bar
from semantic_comedy.scoring import f1
from semantic_comedy.systems import OffenseClassifier, split_train


class FastTextVectors:
    """The FastText word vectors we trained on Short Jokes, and a way to turn jokes into word ids."""

    def __init__(self) -> None:
        # One line per word: "word number number ...". keep_default_na keeps words like "null" as words.
        table = pd.read_csv(FASTTEXT, sep=" ", header=None, index_col=0, quoting=csv.QUOTE_NONE, keep_default_na=False)
        words = list(table.index) + ["xxprof", "xxgroup"]   # the two markers go last, so other ids don't change
        self.vocab = {word: i for i, word in enumerate(words, start=2)}   # rows 0 and 1: padding, unknown
        padding_and_unknown = np.zeros((2, table.shape[1]))
        markers = np.random.default_rng(SEED).normal(0, table.to_numpy().std(), (2, table.shape[1]))
        self.vectors = torch.tensor(np.vstack([padding_and_unknown, table.to_numpy(), markers]), dtype=torch.float32)

    def encode(self, texts: pd.Series) -> tuple[torch.Tensor, torch.Tensor]:
        """Return each text's word ids (padded with 0 to the same length) and each text's length."""
        ids = [torch.tensor([self.vocab.get(word, 1) for word in get_words(text)] or [1]) for text in texts]
        return pad_sequence(ids, batch_first=True), torch.tensor([len(x) for x in ids])

    def embedding(self, freeze: bool = True) -> nn.Embedding:
        """Return the vectors as a layer; frozen vectors are not changed by training."""
        return nn.Embedding.from_pretrained(self.vectors, freeze=freeze, padding_idx=0)


class AttentionNetwork(nn.Module):
    # Word vectors -> BiLSTM (both directions) -> attention-weighted average of the words -> one score per joke.
    def __init__(self, embed: nn.Embedding, hidden_size: int) -> None:
        super().__init__()
        self.embed = embed
        self.lstm = nn.LSTM(embed.embedding_dim, hidden_size, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(2 * hidden_size, 1)   # one score per word: how much it counts
        self.out = nn.Linear(2 * hidden_size, 1)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Return one score per joke (above 0 means offensive)."""
        packed = pack_padded_sequence(self.embed(ids), lengths, batch_first=True, enforce_sorted=False)
        words, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=ids.shape[1])
        word_scores = self.attention(words).squeeze(2)
        word_scores = word_scores.masked_fill(ids == 0, float("-inf"))   # padding gets no weight
        weights = torch.softmax(word_scores, dim=1)                       # each joke's weights add up to 1
        joke = (weights.unsqueeze(2) * words).sum(1)                      # weighted average of the words
        return self.out(joke).squeeze(1)


class AttentionModel(OffenseClassifier):
    """Trains and uses an AttentionNetwork."""

    def __init__(self, vectors: FastTextVectors, recipe: Recipe = ORIGINAL, name: str = "attention + FastText") -> None:
        self.vectors = vectors
        self.recipe = recipe
        self.name = name
        self.text = "marked" if recipe.markers else "text"
        self.network: AttentionNetwork | None = None
        self.heldout_f1 = 0.0

    def fit(self, train: pd.DataFrame, dev: pd.DataFrame | None = None, hidden_size: int = ATTENTION_HIDDEN,
            learning_rate: float = ATTENTION_LEARNING_RATE, freeze: bool = True,
            epochs: int = ATTENTION_EPOCHS, show_progress: bool = True) -> "AttentionModel":
        """Train on 90% of train (+ dev) and keep the epoch with the best F1 on the other 10% of train."""
        torch.manual_seed(SEED)
        learn, held_out = split_train(train, dev)
        ids, lengths = self.vectors.encode(learn[self.text])
        offensive = torch.tensor(learn["offensive"].to_numpy(), dtype=torch.float32)

        network = AttentionNetwork(self.vectors.embedding(freeze), hidden_size)
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
        loss_fn, targets = loss_and_targets(learn, offensive, self.recipe.rating)

        best_f1, best_state = -1.0, None
        with progress_bar(TextColumn("{task.fields[f1]}"), disable=not show_progress) as progress:
            task = progress.add_task(f"training {self.name} (epochs)", total=epochs, f1="")
            for _ in range(epochs):
                network.train()
                for batch in torch.randperm(len(offensive)).split(64):
                    optimizer.zero_grad()
                    loss_fn(network(ids[batch], lengths[batch]), targets[batch], batch).backward()
                    optimizer.step()
                self.network = network
                val_f1 = f1(held_out["offensive"], self.predict(held_out))
                if val_f1 > best_f1:
                    best_f1, best_state = val_f1, copy.deepcopy(network.state_dict())
                progress.update(task, advance=1, f1=f"held-out F1 {val_f1:.3f}, best {best_f1:.3f}")
        network.load_state_dict(best_state)
        self.heldout_f1 = best_f1
        return self

    def predict(self, jokes: pd.DataFrame) -> np.ndarray:
        """Return True/False offensive flags for the jokes."""
        self.network.eval()
        with torch.no_grad():
            scores = self.network(*self.vectors.encode(jokes[self.text]))
        return (scores >= OFFENSE_CUTOFF if self.recipe.rating else scores > 0).numpy()


def loss_and_targets(learn: pd.DataFrame, offensive: torch.Tensor, rating: bool):
    """Return the loss function and what the network should output. Both make offensive and other jokes count
    equally (like class_weight="balanced"). Without the rating option, a yes/no score; with it, the 0-5 rating."""
    pos_weight = (offensive == 0).sum() / (offensive == 1).sum()
    if not rating:
        bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        return (lambda scores, targets, batch: bce(scores, targets)), offensive
    ratings = torch.tensor(learn["offense_rating"].to_numpy(), dtype=torch.float32)
    weights = torch.where(offensive == 1, pos_weight, torch.tensor(1.0))
    weights = weights / weights.mean()
    return (lambda scores, targets, batch: (weights[batch] * (scores - targets) ** 2).mean()), ratings
