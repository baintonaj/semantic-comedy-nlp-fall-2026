# FastText word vectors (trained for this project)

`fasttext.shortjokes.100d.hahackathon.txt` holds 100-dimensional FastText vectors (Bojanowski et al., 2017) that we trained with gensim on the 231,657 Short Jokes plus the 4,932 HaHackathon train jokes. Only the joke text was used, not the labels. The file keeps one vector for every word that appears in the HaHackathon texts.

FastText builds each word's vector from pieces of the word (character n-grams), so misspelled and masked words (like `f*ck`) still get sensible vectors.

Made with `make_vectors.py`. Re-running it gives slightly different vectors, because gensim's training is not exactly repeatable; that is why the vectors are saved here.
