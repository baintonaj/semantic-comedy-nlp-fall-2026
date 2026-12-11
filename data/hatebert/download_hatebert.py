"""Download HateBERT (Caselli et al. 2021) once, so the code can load it without the internet.

Usage (from the repo folder):
    python data/hatebert/download_hatebert.py
Saves the tokenizer and model weights to data/hatebert/model/ (about 440 MB).
HateBERT is BERT-base, retrained on Reddit comments from communities banned for being offensive or hateful.
"""
from pathlib import Path

from transformers import AutoModelForMaskedLM, AutoTokenizer
from transformers import logging as transformers_logging

transformers_logging.set_verbosity_error()   # hide the harmless note about the unused pooler layer

NAME = "GroNLP/hateBERT"
REVISION = "ab7a2d40f6c973cb57e63f23bfa2b51d981d028c"   # the exact version used for results/
OUT = Path("data/hatebert/model")

AutoTokenizer.from_pretrained(NAME, revision=REVISION).save_pretrained(OUT)
AutoModelForMaskedLM.from_pretrained(NAME, revision=REVISION).save_pretrained(OUT)
print("saved", NAME, "to", OUT)
