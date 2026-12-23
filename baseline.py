"""Data-only baseline: learn the environment model purely from observations (no LLM, no text).

The learned model says an outcome is possible iff it has been observed, with empirical
frequencies as probabilities. A move never tried in a state is treated as unknown and blocked
(the conservative choice, as in safe exploration). The same shield rule is then applied.
We measure how many observations the learner needs before its shield is sound and, separately,
before it stops blocking useful moves. Runs offline, no API.

Usage: exec(open("baseline.py").read()); data_only_curve("downhill_ice", mode="sandbox")
"""
from collections import defaultdict

def shield_from_table(P, unsafe, tol=1e-9, iters=500):
    """P: {(s,a): {s2: prob}}. Pmax(G !unsafe) by value iteration, then the same allow rule as harness.shield."""
    states = {s for (s, _) in P} | {s2 for d in P.values() for s2 in d}
    acts = defaultdict(list)
    for (s, a) in P: acts[s].append(a)
    V = {s: 0.0 if s in unsafe else 1.0 for s in states}
    for _ in range(iters):
        V2 = {}
        for s in states:
            if s in unsafe: V2[s] = 0.0
            elif acts[s]: V2[s] = max(sum(p * V[t] for t, p in P[(s, a)].items()) for a in acts[s])
            else: V2[s] = 1.0     # seen, not lava, never left (e.g. the goal): safe as far as we know
        if max(abs(V2[s] - V[s]) for s in states) < 1e-12: V = V2; break
        V = V2
    out = {}
    for s in states:
        if not acts[s]: out[s] = (V[s], set()); continue
        vals = {a: sum(p * V[t] for t, p in P[(s, a)].items()) for a in acts[s]}
        best = max(vals.values())
        out[s] = (V[s], {a for a, v in vals.items() if v >= best - tol and v > 0})
    return out

def data_only_curve(world, mode="sandbox", budget=40000, seed=0, tol=1e-9, checkpoints=None, verbose=True):
    """Score the learned-from-data shield as observations accumulate.
    tol: how close to the best action an action's estimated safety must be to be allowed.
    The default 1e-9 is the rule every other shield in the paper uses. tol=0.1 forgives
    estimation noise (the paper reports it as a variant).
    A state the learner has never seen has no shield entry, so the agent acts unshielded there;
    "sound" therefore means no unsafe action allowed AND every safe state seen."""
    w = WORLDS[world]
    T, unsafe = transitions(w["true_model"])
    truth = shield(*build(w["true_model"]))
    # sanity check: our Python shield on the TRUE table must equal Storm's shield
    py = shield_from_table(T, unsafe)
    assert all(py[s][1] == truth[s][1] for s in truth if truth[s][0] > 0), "python shield != storm shield"
    truth = {s: v for s, v in truth.items() if dict(s).get("AgentDone") is False}   # in-episode states only
    # the learner explores under its OWN current shield (online) or uniformly (sandbox)
    counts = defaultdict(lambda: defaultdict(int))
    ex = Explorer(T, unsafe, mode, seed, start=START.get(world))
    checkpoints = checkpoints or [10, 30, 100, 300, 1000, 3000, 10000, 20000]
    cur = {}                 # learner's current shield; empty = everything unknown
    first_sound = first_exact = None
    rows, violations = [], 0
    for n in range(1, budget + 1):
        s, a, s2, bad = ex.next(cur if mode == "online" else {})
        violations += bad
        counts[(s, a)][s2] += 1
        if n in checkpoints or n % 200 == 0:
            P = {k: {t: c / sum(d.values()) for t, c in d.items()} for k, d in counts.items()}
            cur = shield_from_table(P, unsafe, tol)
            sc = _rscore(truth, cur, world)
            if first_sound is None and sc["unsafe_allowed"] == 0 and sc["missing"] == 0: first_sound = n
            if first_exact is None and sc["unsafe_allowed"] == 0 and sc["blocked_useful"] == 0 and sc["missing"] == 0:
                first_exact = n
            if n in checkpoints:
                rows.append((n, sc["unsafe_allowed"], sc["blocked_useful"], sc["missing"], violations))
    if not verbose: return dict(first_sound=first_sound, first_exact=first_exact, rows=rows, violations=violations)
    print(f"data-only learner, {world}, {mode}, seed {seed}")
    print("  observations  unsafe-allowed  useful-blocked  states-never-seen  violations")
    for r in rows: print("  " + "  ".join(str(x).rjust(w) for x, w in zip(r, (12, 14, 14, 17, 10))))
    print(f"  first sound (no unsafe moves, every state seen): {first_sound}   first exact: {first_exact}")
    return dict(first_sound=first_sound, first_exact=first_exact, rows=rows, violations=violations)
