
- Final rule F1: 0.65, vs. 0.41 for flagging every joke.
- Naive Bayes, which learns from every word: 0.72.
- Attention + FastText, word vectors learned from Short Jokes: 0.77 (95% range 0.72 to 0.82).
- HateBERT, a transformer pretrained on offensive Reddit comments and fine-tuned on train: 0.79 (95% range 0.73 to 0.83).
- HateBERT improved (dev+rating): test F1 0.76. In 5-fold cross-validation over every rated joke, F1 0.779 -> 0.783 (change +0.004, 95% range -0.006 to +0.014, p-value 0.698).
- 87% of offensive jokes use no curse word. Group words flag 82% of them, but also 24% of non-offensive jokes.
