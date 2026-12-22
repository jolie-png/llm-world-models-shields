# LLM-Written World Models and the Soundness of Safety Shields

Code and data for the final paper in *New Directions in Computing: Neurosymbolic AI* (Columbia Uni, Fall 2026).
Anjolaoluwa Fajemisin · amf2320@columbia.edu

An LLM writes a PRISM model of a grid world from an English description. Storm builds a safety shield from it,
and the shield is compared in every state with the shield built from the true model.

## Contents

| File | Purpose |
|---|---|
| `shield_experiment.ipynb` | Runs every experiment in the paper |
| `harness.py` | Prompts, model generation, shield construction and comparison |
| `extras.py`, `extras2.py`, `extras3.py` | Omission sweep, hedging, game-reading shield, Proposition 1 check |
| `rl.py`, `baseline.py` | Q-learning under each shield; data-only baseline |
| `gen.py` | Procedurally generated worlds |
| `true_models/` | True PRISM models |
| `models/llm_models.zip` | Every LLM-written model |

## Reproduce

No API key is needed to check the results, of course:

```python
import harness as H
truth = H.shield(*H.build('true_models/downhill_true.prism'))
cand  = H.shield(*H.build('<an LLM model file>.prism'))
print(H.diff(truth, cand)['unsafe_allowed'])
```

To rerun the experiments, open the notebook in Colab, add `GEMINI_API_KEY` and `OPENAI_API_KEY` to Colab Secrets,
and run the cells in order.

## Requirements

Python 3, stormpy, MinigridSafe. Versions are listed in Appendix D of the paper.
