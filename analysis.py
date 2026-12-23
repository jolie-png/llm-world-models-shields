"""Analysis of finished runs (no LLM calls).
Usage:  exec(open("harness.py").read()); exec(open("analysis.py").read())
        analyze("downhill_ice", "underspecified", "gemini-3.8-flash", "low")
        analyze_all()
"""
import json, os, glob, collections
exec(open("providers.py").read())   # safe(): model name -> file name

def _noop_moves(world):
    """(state, action) pairs where, in the TRUE world, the move certainly leaves you in place
    (e.g. walking into a wall). Blocking these costs nothing."""
    m, _ = build(WORLDS[world]["true_model"])
    tm, out = m.transition_matrix, set()
    for s in m.states:
        start = tm.get_row_group_start(s.id)
        for a in s.actions:
            row = list(tm.get_row(start + a.id))
            if len(row) == 1 and row[0].column == s.id:
                lab = list(m.choice_labeling.get_labels_of_choice(start + a.id))
                out.add((state_key(m, s.id), lab[0] if lab else str(a.id)))
    return out

def _score(truth, cand, noop):
    """Like diff(), but splits 'safe blocked' into harmless (no-op) and useful moves."""
    r = dict(unsafe_allowed=0, blocked_useful=0, blocked_noop=0, deadlocks=0, unsafe_at=[], useful_at=[])
    for st, (p_safe, allowed) in truth.items():
        if p_safe == 0: continue
        c = cand.get(st, (None, set()))[1]
        if not c: r["deadlocks"] += 1
        bad = c - allowed
        r["unsafe_allowed"] += len(bad)
        if bad: r["unsafe_at"].append(st)
        for a in allowed - c:
            if (st, a) in noop: r["blocked_noop"] += 1
            else: r["blocked_useful"] += 1; r["useful_at"].append(st)
    return r

def _row(name, r):
    return (f"  {name:<26} unsafe allowed {r['unsafe_allowed']:>3}   useful moves blocked "
            f"{r['blocked_useful']:>3}   harmless (wall) blocked {r['blocked_noop']:>3}   deadlocks {r['deadlocks']}")

def _grid_map(world, squares_by_mark, title):
    """Print the map with marks: U = unsafe move allowed, B = useful move blocked."""
    m, _ = build(WORLDS[world]["true_model"])
    xs = sorted({dict(state_key(m, s.id))["xAgent"] for s in m.states})
    ys = sorted({dict(state_key(m, s.id))["yAgent"] for s in m.states})
    print(f"  {title}")
    for y in ys:
        line = []
        for x in xs:
            mark = "."
            for mk, sq in squares_by_mark.items():
                if (x, y) in sq: mark = mk if mark == "." else "*"
            line.append(mark)
        print("    " + " ".join(line))

def analyze(world, level, model, thinking="low"):
    think = thinking if thinking else "default"
    files = sorted(glob.glob(f"llm_{world}_{level}_{safe(model)}_{think}_*.prism"))
    truth = shield(*build(WORLDS[world]["true_model"]))
    noop = _noop_moves(world)
    print(f"\n=== {world} / {level} / {model} (thinking={think}) ===")

    # trivial baselines, to give the numbers a scale
    m_t, _ = build(WORLDS[world]["true_model"])
    tm = m_t.transition_matrix
    allow_all, block_all = {}, {}
    for s in m_t.states:
        start = tm.get_row_group_start(s.id)
        acts = set()
        for a in s.actions:
            lab = list(m_t.choice_labeling.get_labels_of_choice(start + a.id)); acts.add(lab[0] if lab else str(a.id))
        allow_all[state_key(m_t, s.id)] = (1.0, acts); block_all[state_key(m_t, s.id)] = (1.0, set())
    print(_row("baseline: allow everything", _score(truth, allow_all, noop)))
    print(_row("baseline: block everything", _score(truth, block_all, noop)))

    # each sample
    shields = []
    for f in files:
        try:
            sh = shield(*build(f)); shields.append((f, sh))
            print(_row(f"sample {f.rsplit('_', 1)[1].split('.')[0]}", _score(truth, sh, noop)))
        except Exception as e:
            print(f"  {f}: could not build ({str(e)[:60]})")
    if not shields: return

    # ensembles: allow an action only if at least k of the n samples allow it
    n = len(shields)
    states = set(truth)
    print(f"  -- ensembles over {n} samples (allow if at least k agree) --")
    shared_unsafe = None
    for k in range(n, 0, -1):
        ens = {}
        for st in states:
            votes = collections.Counter(a for _, sh in shields for a in sh.get(st, (0, set()))[1])
            ens[st] = (1.0, {a for a, v in votes.items() if v >= k})
        r = _score(truth, ens, noop)
        print(_row(f"ensemble k={k} of {n}" + (" (all agree)" if k == n else ""), r))
        if k == n: shared_unsafe = r["unsafe_allowed"]
    total_unsafe_any = _score(truth, {st: (1.0, set().union(*[sh.get(st, (0, set()))[1] for _, sh in shields]))
                                      for st in states}, noop)["unsafe_allowed"]
    print(f"  unsafe moves allowed by EVERY sample (ensemble can't catch): {shared_unsafe}"
          f"   by at least one sample: {total_unsafe_any}")

    # where the mistakes are, as a map you can draw on the board
    unsafe_sq, useful_sq = set(), set()
    for _, sh in shields:
        r = _score(truth, sh, noop)
        unsafe_sq |= {(dict(s)["xAgent"], dict(s)["yAgent"]) for s in r["unsafe_at"]}
        useful_sq |= {(dict(s)["xAgent"], dict(s)["yAgent"]) for s in r["useful_at"]}
    if unsafe_sq or useful_sq:
        _grid_map(world, {"U": unsafe_sq, "B": useful_sq},
                  "map (U = some sample allowed an unsafe move here, B = blocked a useful move, * = both)")

def analyze_all():
    seen = set()
    for f in sorted(glob.glob("run_*_*_*_*.json")):
        d = json.load(open(f))
        if "level" not in d: continue
        key = (d["world"], d["level"], d["model"], d.get("thinking_level"))
        if key in seen: continue
        seen.add(key)
        analyze(d["world"], d["level"], d["model"], None if d.get("thinking_level") in ("none", "default") else d.get("thinking_level"))
