"""HateBERT (Caselli et al. 2021), fine-tuned to answer: offensive or not."""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import logging as transformers_logging

from semantic_comedy.attention import loss_and_targets
from semantic_comedy.config import (CACHE, DEVICE, HATEBERT, HATEBERT_EPOCHS, HATEBERT_LEARNING_RATE, OFFENSE_CUTOFF,
                                    ORIGINAL, SEED, Recipe)
from semantic_comedy.progress import progress_bar
from semantic_comedy.scoring import f1
from semantic_comedy.systems import OffenseClassifier, split_train

MAX_TOKENS = 128   # word pieces per joke; the longest train joke has 136
transformers_logging.set_verbosity_error()   # hide the note that the yes/no layer on top is new
transformers_logging.disable_progress_bar()   # main.py prints its own progress


class HateBERTModel(OffenseClassifier):
    """Fine-tunes, saves, loads and uses HateBERT. Training always starts from HateBERT before fine-tuning."""

    def __init__(self, recipe: Recipe = ORIGINAL, name: str = "HateBERT") -> None:
        self.recipe = recipe
        self.name = name
        self.text = "marked" if recipe.markers else "text"
        self.tokenizer = AutoTokenizer.from_pretrained(HATEBERT)
        if recipe.markers:
            self.tokenizer.add_tokens(["xxprof", "xxgroup"])   # each marker becomes one new word piece
        self.model = None
        self.heldout_f1 = 0.0

    def tokens(self, texts: pd.Series) -> dict[str, torch.Tensor]:
        """Return the texts as HateBERT word-piece ids, padded to the same length, on DEVICE."""
        return self.tokenizer(list(texts), padding=True, truncation=True, max_length=MAX_TOKENS,
                              return_tensors="pt").to(DEVICE)

    def fit(self, train: pd.DataFrame, dev: pd.DataFrame | None = None, learning_rate: float = HATEBERT_LEARNING_RATE,
            epochs: int = HATEBERT_EPOCHS, show_progress: bool = True) -> "HateBERTModel":
        """Fine-tune on 90% of train (+ dev) and keep the epoch with the best F1 on the other 10% of train."""
        torch.manual_seed(SEED)
        learn, held_out = split_train(train, dev)
        offensive = torch.tensor(learn["offensive"].to_numpy(), dtype=torch.float32)

        model = AutoModelForSequenceClassification.from_pretrained(HATEBERT, num_labels=1)   # one score per joke
        if self.recipe.markers:
            model.resize_token_embeddings(len(self.tokenizer))
        model = model.to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        loss_fn, targets = loss_and_targets(learn, offensive, self.recipe.rating)   # the same losses as attention

        best_f1, best_state = -1.0, None
        for epoch in range(epochs):
            model.train()
            batches = torch.randperm(len(offensive)).split(32)
            with progress_bar(disable=not show_progress) as progress:
                for batch in progress.track(batches, description=f"{self.name}, epoch {epoch + 1} of {epochs}"):
                    optimizer.zero_grad()
                    scores = model(**self.tokens(learn[self.text].iloc[batch.numpy()])).logits[:, 0].cpu()
                    loss_fn(scores, targets[batch], batch).backward()
                    optimizer.step()
            self.model = model
            val_f1 = f1(held_out["offensive"], self.predict(held_out))
            if show_progress:
                print(f"    held-out F1 after epoch {epoch + 1}: {val_f1:.3f}")
            if val_f1 > best_f1:
                best_f1, best_state = val_f1, copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        self.heldout_f1 = best_f1
        return self

    def save(self, folder: Path) -> None:
        """Save the fine-tuned model and its held-out F1."""
        self.model.save_pretrained(folder)
        (folder / "heldout_f1.txt").write_text(f"{self.heldout_f1:.3f}")

    def load(self, folder: Path) -> "HateBERTModel":
        """Load a model saved by save()."""
        self.model = AutoModelForSequenceClassification.from_pretrained(folder).to(DEVICE)
        self.heldout_f1 = float((folder / "heldout_f1.txt").read_text())
        return self

    def fit_or_load(self, train: pd.DataFrame, dev: pd.DataFrame | None = None) -> "HateBERTModel":
        """Load the saved model for this recipe if there is one; otherwise fine-tune and save it.
        (GPU training is not exactly repeatable, so saving keeps the results the same on every run.)"""
        folder = CACHE / ("hatebert_finetuned" if self.recipe == ORIGINAL else f"hatebert_{self.recipe.label()}")
        if folder.exists():
            print(f"  loading the saved {self.name} ({self.recipe.label()}) from {folder}/ (delete it to train again)")
            return self.load(folder)
        self.fit(train, dev)
        self.save(folder)
        return self

    def scores(self, texts: pd.Series) -> np.ndarray:
        """Return the model's score for each text, 64 texts at a time: a 0-5 rating with the rating option,
        otherwise how sure it is that the text is offensive (0 to 1)."""
        self.model.eval()
        scores = []
        with torch.no_grad():
            for batch in DataLoader(list(texts), batch_size=64):   # in order, 64 texts at a time
                out = self.model(**self.tokens(batch)).logits[:, 0]
                scores.append((out if self.recipe.rating else torch.sigmoid(out)).cpu().numpy())
        return np.concatenate(scores)

    def predict(self, jokes: pd.DataFrame) -> np.ndarray:
        """Return the model's flags."""
        scores = self.scores(jokes[self.text])
        return scores >= OFFENSE_CUTOFF if self.recipe.rating else scores > 0.5

