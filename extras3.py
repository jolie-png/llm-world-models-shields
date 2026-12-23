"""Proposition check + comparison with a learned-model shield. No API calls."""
import glob, statistics, collections

def keyed_choices(path):
    m, ch, bad = _choices(path)
    K = {s: state_key(m, s) for s in ch}
    C = {K[s]: {a: [{K[t]: p for t, p in c} for c in cs] for a, cs in d.items()} for s, d in ch.items()}
    return C, {K[s] for s in bad}

def _sup(c): return {t for t, p in c.items() if p > 0}

def covers(path, world):
    T, unsafe = transitions(WORLDS[world]["true_model"])
    C, _ = keyed_choices(path)
    for (s, a), outs in T.items():
        if s in unsafe or dict(s).get("AgentDone") is not False: continue
        cs = C.get(s, {}).get(a)
        if not cs: return False
        if not _sup(outs) <= set().union(*[_sup(c) for c in cs]): return False
    return True

def qual_game_shield(path):
    C, bad = keyed_choices(path)
    ok = lambda W, cs: all(_sup(c) <= W for c in cs)
    W = {s for s in C if s not in bad}
    while True:
        W2 = {s for s in W if any(ok(W, cs) for cs in C[s].values())}
        if W2 == W: break
        W = W2
    return {s: (1.0 if s in W else 0.0, {a for a, cs in C[s].items() if s in W and ok(W, cs)}) for s in C}

def _world_of(f):
    name = f.split("_", 1)[1]
    return next((w for w in sorted(WORLDS, key=len, reverse=True) if name.startswith(w + "_")), None)

def proposition_check(pattern_list=("llm_*.prism", "rep_*.prism")):
    truths, rows, broken = {}, collections.defaultdict(lambda: [0, 0, 0, 0, 0]), []
    for f in sorted(f for p in pattern_list for f in glob.glob(p)):
        w = _world_of(f)
        if w is None: continue
        try:
            if w not in truths: truths[w] = shield(*build(WORLDS[w]["true_model"]))
            cov = covers(f, w); r = diff(truths[w], qual_game_shield(f))
        except Exception:
            continue
        t = rows[w]; t[0] += 1
        if cov:
            t[1] += 1
            if r["unsafe_allowed"] == 0: t[2] += 1
            else: t[3] += 1; broken.append((f, r["unsafe_allowed"]))
        elif r["unsafe_allowed"] > 0: t[4] += 1
    print(f"{'world':16s} {'models':>7s} {'cover':>6s} {'cover & sound':>14s} {'cover & UNSOUND':>16s} {'no cover & unsound':>19s}")
    tot = [0] * 5
    for w, t in sorted(rows.items()):
        print(f"{w:16s} {t[0]:>7d} {t[1]:>6d} {t[2]:>14d} {t[3]:>16d} {t[4]:>19d}")
        tot = [a + b for a, b in zip(tot, t)]
    print(f"{'all':16s} {tot[0]:>7d} {tot[1]:>6d} {tot[2]:>14d} {tot[3]:>16d} {tot[4]:>19d}")
    print("models that break the proposition (cover but unsound):", broken or "none")

def learned_shield_comparison(seeds=10, online_budget=3000, guard_sandbox_seeds=3, guard_budget=40000):
    for world in ["downhill_ice", "patrol_guard"]:
        rs = [data_only_curve(world, mode="online", seed=s, budget=online_budget, verbose=False) for s in range(seeds)]
        v = [r["violations"] for r in rs]; snd = sum(r["first_sound"] is not None for r in rs)
        print(f"{world:13s} ONLINE {online_budget} steps, {seeds} seeds: violations mean {statistics.mean(v):.1f} "
              f"(min {min(v)}, max {max(v)}); sound by the end in {snd}/{seeds}")
    g = [data_only_curve("patrol_guard", mode="sandbox", seed=s, budget=guard_budget, verbose=False)
         for s in range(guard_sandbox_seeds)]
    print("patrol_guard SANDBOX first sound per seed:", [r["first_sound"] for r in g],
          " first exact:", [r["first_exact"] for r in g])
