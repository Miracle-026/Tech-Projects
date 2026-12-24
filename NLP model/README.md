# NLP Continual Learning (unfinished prototype)

An early experiment in continual learning: training a language model on new tasks without it forgetting the old ones.

**This project isn't finished or validated, and it has no benchmark results.** An earlier version of this README listed scores that no code or results in this repo support, so they were removed.

## What's here

| Technique | Task | Code |
|---|---|---|
| Elastic Weight Consolidation (EWC) | Sentiment | `src/models/ewc_sentiment.py` |
| Experience replay | Text classification | `src/models/replay_classifier.py` |
| Progressive networks | Language modelling | `src/models/progressive_lm.py` |
| Gradient Episodic Memory (GEM) | Named entity recognition | `src/models/gem_ner.py` |
| Online learning | Intent detection | `src/models/online_intent.py` |

## Known gaps

- The sample datasets have only 2 to 4 examples each, which shows the file format but can't train a useful model.
- Many tests don't match the code. In `test_core.py` and `test_utils.py`, 3 of 10 pass. `test_models.py` also needs the `textattack` package, which isn't in `requirements.txt`, and hasn't been checked.
- There's no training script for the EWC model.
- The guides in `docs/` and the changelog describe planned behaviour, and some are incomplete.

## Next step

Start again with one technique and one real dataset, and measure how much the model forgets compared with ordinary fine-tuning.
