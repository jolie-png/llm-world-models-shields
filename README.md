# LLM-Written World Models and the Soundness of Safety Shields

Code and data for the final paper in *New Directions in Computing: Neurosymbolic AI* (Columbia University, Fall 2026).
Anjolaoluwa Fajemisin · amf2320@columbia.edu

An LLM writes a PRISM model of a grid world from an English description. Storm builds a safety shield from it,
and the shield is compared in every state with the shield built from the true model.

## Contents

| File | Purpose |
|---|---|
| `shield_experiment.ipynb` | Runs every experiment in the paper |
| `harness.py` | Prompts, model generation, shield construction and comparison |
| `experiment.py`, `providers.py` | Sampling runs and API clients |
| `make_*_world.py` | True models of the hand-built worlds, checked against the simulator |
| `analysis.py`, `extras.py`, `extras2.py`, `extras3.py` | Analysis, omission sweep, hedging, game-reading shield, Proposition 1 check |
| `repair.py`, `baseline.py`, `rl.py` | Repair loop, data-only baseline, Q-learning |
| `gen.py` | Procedurally generated worlds |
| `evidence_generated.py` | Evidence of absence vs. explain-only repair on 12 generated ice worlds (Colab cell, Gemini) |
| `regrade_generated.py` | Regrades those repaired models with the game-reading shield (no API) |
| `true_models/` | True PRISM models |
| `models/llm_models.zip` | Every LLM-written model |

## Reproduce

No API key is needed to check the results. Unzip `models/llm_models.zip` into `models/`, then:

```python
import harness as H, gen
gen.register(gen.sample_world(1), 'true_models/', H)          # rebuilds generated world 1
truth = H.shield(*H.build('true_models/gen0001_ice_true.prism'))
cand  = H.shield(*H.build('models/gen_pilot/llm_gen0001_ice_omit_ice_gpt_0.prism'))
print(H.diff(truth, cand)['unsafe_allowed'])                  # 20
```

To rerun the experiments, open the notebook in Colab, add `GEMINI_API_KEY`, `OPENAI_API_KEY`, and `HF_TOKEN`
to Colab Secrets, and run the cells in order.

## Requirements

Python 3, stormpy, MinigridSafe. Versions are listed in Appendix D of the paper.
