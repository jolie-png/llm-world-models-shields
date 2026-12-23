"""Duplicate-label check + game (adversarial) reading of nondeterminism. No API calls."""
import glob

def _choices(path):
    m, _ = build(path)
    bad = set(m.labeling.get_states(danger_label(stormpy.parse_prism_program(path))))
    tm, ch = m.transition_matrix, {}
    for s in m.states:
        start, d = tm.get_row_group_start(s.id), {}
        for a in s.actions:
            row = start + a.id
            lab = list(m.choice_labeling.get_labels_of_choice(row))
            d.setdefault(lab[0] if lab else str(a.id), []).append([(e.column, e.value) for e in tm.get_row(row)])
        ch[s.id] = d
    return m, ch, bad

def dup_states(path):
    _, ch, _ = _choices(path)
    return sum(any(len(cs) > 1 for cs in d.values()) for d in ch.values())

def game_shield(path, iters=2000):
    """Several choices under ONE label = the environment's choice (worst case); different labels = the agent's (best case)."""
    m, ch, bad = _choices(path)
    V = {s: 0.0 if s in bad else 1.0 for s in ch}
    for _ in range(iters):
        V2 = {s: 0.0 if s in bad else
              max((min(sum(p * V[t] for t, p in c) for c in cs) for cs in d.values()), default=1.0)
              for s, d in ch.items()}
        done = max(abs(V2[s] - V[s]) for s in V) < 1e-12
        V = V2
        if done: break
    out = {}
    for s, d in ch.items():
        vals = {a: min(sum(p * V[t] for t, p in c) for c in cs) for a, cs in d.items()}
        if vals:
            best = max(vals.values())
            out[state_key(m, s)] = (V[s], {a for a, v in vals.items() if v >= best - 1e-9 and v > 0})
    return out
