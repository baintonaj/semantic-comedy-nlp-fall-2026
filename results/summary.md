
- Final rule F1: 0.65, vs. 0.41 for flagging every joke.
- Naive Bayes, which learns from every word: 0.72.
- Attention + FastText, word vectors learned from Short Jokes: 0.77 (95% range 0.72 to 0.82).
- HateBERT, a transformer pretrained on offensive Reddit comments and fine-tuned on train: 0.76 (95% range 0.71 to 0.81).
- HateBERT improved (rating): test F1 0.76. In 5-fold cross-validation over every rated joke, F1 0.784 -> 0.789 (change +0.005, 95% range -0.005 to +0.015, p-value 0.447).
- 87% of offensive jokes use no curse word. Group words flag 82% of them, but also 24% of non-offensive jokes.
