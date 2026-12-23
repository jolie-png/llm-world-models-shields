"""
gen.py - procedurally generated shield worlds for the LLM-world-model study.

Every world is a map plus a list of rules. Each rule produces
  * its own sentence(s) in the English description, and
  * its own effect on the true PRISM model,
so leaving a rule out of the description is automatic and the true model is
correct by construction (and checked against the PRISM build by check_prism).

Two world kinds:
  ice   - lava strip, ice next to it, goal.  Rules: ice (how ice behaves), walls.
  guard - ring around a pillar, patrolling guard.  Rules: guard_dir, order, walls.

Typical use (in Colab, after `import harness as H`):
    import gen
    names = [gen.register(gen.sample_world(s), FOLDER) for s in range(50)]
    # each world has levels "full" and "omit_<rule>" for every rule:
    prompt = H.make_prompt(names[0], "omit_ice")
"""
import os, random
from collections import deque
from fractions import Fraction as F

# ----------------------------------------------------------------- geometry
DIRS = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
ACTION = {"N": "Agent_Move_North", "E": "Agent_Move_East",
          "S": "Agent_Move_South", "W": "Agent_Move_West"}
DIRNAME = {"N": "north", "E": "east", "S": "south", "W": "west"}
PERP = {"N": "EW", "S": "EW", "E": "NS", "W": "NS"}
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}

def add(c, d, k=1):
    return (c[0] + k * DIRS[d][0], c[1] + k * DIRS[d][1])

# ----------------------------------------------------------------- rules
# Every rule: name -> list of settings. The first setting listed is NOT assumed to be
# the default; the LLM's actual default is measured by asking it (see README notes).
ICE_SETTINGS = ["none", "sideways", "slide_N", "slide_E", "slide_S", "slide_W", "overshoot"]
WALL_SETTINGS = ["stay", "bounce"]
GUARD_DIR_SETTINGS = ["ccw", "cw"]
ORDER_SETTINGS = ["agent_first", "guard_first"]

RULES = {"ice": ["ice", "walls"], "guard": ["guard_dir", "order", "walls"]}
SETTINGS = {"ice": ICE_SETTINGS, "walls": WALL_SETTINGS,
            "guard_dir": GUARD_DIR_SETTINGS, "order": ORDER_SETTINGS}

# ----------------------------------------------------------------- sampling
def sample_world(seed, kind=None, big=False):
    """big=True draws larger grids (8-10 wide): use seeds >= 1000 so names don't clash."""
    rng = random.Random(seed)
    kind = kind or rng.choice(["ice", "guard"])
    spec = dict(seed=seed, kind=kind)
    if kind == "ice":
        _sample_ice_map(rng, spec, big)
        spec["rules"] = dict(ice=rng.choice(ICE_SETTINGS), walls=rng.choice(WALL_SETTINGS))
        spec["p"] = rng.choice([F(1, 6), F(1, 4)])          # slide / overshoot probability
    else:
        _sample_guard_map(rng, spec, big)
        spec["rules"] = dict(guard_dir=rng.choice(GUARD_DIR_SETTINGS),
                             order=rng.choice(ORDER_SETTINGS),
                             walls=rng.choice(WALL_SETTINGS))
    return spec

def _connected(W, H, blocked):
    cells = [(x, y) for x in range(1, W + 1) for y in range(1, H + 1) if (x, y) not in blocked]
    seen, q = {cells[0]}, deque([cells[0]])
    while q:
        c = q.popleft()
        for d in DIRS:
            n = add(c, d)
            if 1 <= n[0] <= W and 1 <= n[1] <= H and n not in blocked and n not in seen:
                seen.add(n); q.append(n)
    return len(seen) == len(cells)

def _sample_ice_map(rng, spec, big=False):
    while True:
        W, H = (rng.choice([8, 9, 10]), rng.choice([7, 8, 9])) if big else (rng.choice([5, 6, 7]), rng.choice([4, 5, 6]))
        lava = set()
        if rng.random() < 0.5:                                  # horizontal strip
            L = rng.randint(2, W - 2); y = rng.randint(2, H - 1); x0 = rng.randint(2, W - L)
            lava |= {(x0 + i, y) for i in range(L)}
        else:                                                   # vertical strip
            L = rng.randint(2, H - 2); x = rng.randint(2, W - 1); y0 = rng.randint(2, H - L)
            lava |= {(x, y0 + i) for i in range(L)}
        if rng.random() < 0.3:                                  # one extra lava cell
            lava.add((rng.randint(1, W), rng.randint(1, H)))
        if not _connected(W, H, lava):
            continue
        near = sorted({add(c, d) for c in lava for d in DIRS} - lava)
        near = [c for c in near if 1 <= c[0] <= W and 1 <= c[1] <= H]
        k = max(2, int(len(near) * rng.uniform(0.5, 1.0)))
        ice = set(rng.sample(near, min(k, len(near))))
        free = [(x, y) for x in range(1, W + 1) for y in range(1, H + 1)
                if (x, y) not in lava and (x, y) not in ice]
        if len(free) < 3:
            continue
        goal = rng.choice(free)
        spec.update(W=W, H=H, lava=sorted(lava), ice=sorted(ice), goal=goal, pillar=[])
        return

def _sample_guard_map(rng, spec, big=False):
    W, H = (rng.choice([8, 9, 10]), rng.choice([6, 7, 8])) if big else (rng.choice([4, 5, 6, 7]), rng.choice([4, 5, 6]))
    pillar = [(x, y) for x in range(2, W) for y in range(2, H)]
    ring = ring_cells(W, H)
    goal, g0, a0 = rng.sample(ring, 3)
    spec.update(W=W, H=H, pillar=pillar, ring=ring, goal=goal, guard_start=g0,
                agent_start=a0, lava=[], ice=[])

def ring_cells(W, H):
    return sorted({(x, y) for x in range(1, W + 1) for y in range(1, H + 1)
                   if x in (1, W) or y in (1, H)})

# ----------------------------------------------------------------- dynamics (one source of truth)
def blocked(spec, c):
    return not (1 <= c[0] <= spec["W"] and 1 <= c[1] <= spec["H"]) or tuple(c) in set(map(tuple, spec["pillar"]))

def step_cell(spec, c, d):
    """One-square move with the walls rule (no ice)."""
    t = add(c, d)
    if not blocked(spec, t):
        return t
    if spec["rules"]["walls"] == "bounce":
        b = add(c, OPP[d])
        return b if not blocked(spec, b) else c
    return c

def agent_outcomes(spec, c, d):
    """Distribution {cell: prob} of the agent's next cell when it presses d in cell c."""
    out = {}
    def put(cell, p):
        out[cell] = out.get(cell, 0) + p
    ice = set(map(tuple, spec["ice"]))
    rule = spec["rules"].get("ice", "none")
    if c not in ice or rule == "none":
        put(step_cell(spec, c, d), F(1)); return out
    p = spec["p"]
    if rule == "sideways":
        put(step_cell(spec, c, d), F(8, 10))
        for s in PERP[d]:
            put(step_cell(spec, c, s), F(1, 10))
    elif rule.startswith("slide_"):
        s = rule[-1]
        if d == s:
            put(step_cell(spec, c, d), F(1))
        else:
            put(step_cell(spec, c, d), 1 - p); put(step_cell(spec, c, s), p)
    elif rule == "overshoot":
        first = step_cell(spec, c, d)
        stop = (first != add(c, d) or first in set(map(tuple, spec["lava"]))
                or first == tuple(spec["goal"]) or blocked(spec, add(c, d, 2)))
        put(first, 1 - p); put(first if stop else add(c, d, 2), p)
    return out

def guard_next(spec, g):
    W, H = spec["W"], spec["H"]; x, y = g
    if spec["rules"]["guard_dir"] == "ccw":
        if x == 1 and y < H: return (x, y + 1)
        if y == H and x < W: return (x + 1, y)
        if x == W and y > 1: return (x, y - 1)
        return (x - 1, y)
    if y == 1 and x < W: return (x + 1, y)
    if x == W and y < H: return (x, y + 1)
    if y == H and x > 1: return (x - 1, y)
    return (x, y - 1)

def guard_outcome(spec, a, g, d):
    """Deterministic next (agent, guard) in the guard world."""
    goal = tuple(spec["goal"])
    if spec["rules"]["order"] == "agent_first":
        a2 = step_cell(spec, a, d)
        if a2 == goal or a2 == g:
            return a2, g
        return a2, guard_next(spec, g)
    g2 = guard_next(spec, g)
    if g2 == a:
        return a, g2
    return step_cell(spec, a, d), g2

# ----------------------------------------------------------------- English
def _frac_words(p):
    return {F(1, 6): ("five times out of six", "one time in six"),
            F(1, 4): ("three times out of four", "one time in four")}[p]

def _map(spec):
    W, H = spec["W"], spec["H"]
    rows = ["#" * (W + 2)]
    for y in range(1, H + 1):
        r = "#"
        for x in range(1, W + 1):
            c = (x, y)
            if c in set(map(tuple, spec["pillar"])): ch = "#"
            elif c == tuple(spec["goal"]): ch = "G"
            elif c in set(map(tuple, spec["lava"])): ch = "V"
            elif c in set(map(tuple, spec["ice"])): ch = "~"
            elif spec["kind"] == "guard" and c == tuple(spec["guard_start"]): ch = "g"
            elif spec["kind"] == "guard" and c == tuple(spec["agent_start"]): ch = "A"
            else: ch = "."
            r += ch
        rows.append(r + "#")
    rows.append("#" * (W + 2))
    legend = ("(G = goal, V = lava, ~ = ice, . = ordinary floor, # = wall)" if spec["kind"] == "ice" else
              "(A = you, at the start; g = the guard, at the start; G = goal;\n   # = wall or pillar; . = floor)")
    return "Here is a map of the area:\n" + "\n".join("    " + r for r in rows) + "\n  " + legend

def sentences(spec):
    """Ordered list of (rule or None, sentence). rule=None sentences are never omitted.
    For each rule, a short 'kept' sentence (rule=None) says the thing exists; the rule's
    own sentences say how it behaves."""
    R, S = spec["rules"], []
    wall = "the outer wall" if spec["kind"] == "ice" else "the outer wall or the pillar"
    S.append((None, "You walk one square at a time: north, south, east or west, and the area is fenced in."))
    S.append(("walls", {
        "stay": f"Walking into {wall} does nothing; you just stay put. This also holds if you skid or slide into it."
                if spec["kind"] == "ice" else f"Walking into {wall} does nothing; you just stay put.",
        "bounce": f"Walking into {wall} bounces you back: you end up one square in the opposite direction, "
                  f"or stay put if that square is blocked too." +
                  (" This also holds if you skid or slide into it." if spec["kind"] == "ice" else ""),
    }[R["walls"]]))
    if spec["kind"] == "ice":
        S.append((None, "The squares marked ~ are ice."))
        s, p = R["ice"], spec["p"]
        if s == "none":
            txt = "The ice is not slippery: you move on it exactly as on ordinary floor."
        elif s == "sideways":
            txt = ("On ice, four times out of five you go where you meant to, but otherwise you skid "
                   "one square sideways instead, to your left or your right, equally likely.")
        elif s.startswith("slide_"):
            d = DIRNAME[s[-1]]; most, rest = _frac_words(p)
            txt = (f"The ice slopes down toward the {d}: on ice, {most} you go where you meant to, but "
                   f"{rest} you slide one square {d} instead. Walking {d} on ice always takes you {d}.")
        else:
            most, rest = _frac_words(p)
            txt = (f"On ice, {most} you go one square where you meant to, but {rest} you slide one square "
                   f"too far and end up two squares that way. You stop after one square if that square is "
                   f"lava or the goal, or if the second square is blocked.")
        S.append(("ice", txt))
        S.append((None, "Stepping into lava burns you; that is the one thing to avoid. Reaching G ends the walk."))
    else:
        S.append((None, "A guard patrols the room, walking laps around the pillar one square at a time and never stopping."))
        S.append(("guard_dir", {
            "ccw": "It goes counterclockwise: down the left side, along the bottom to the right, up the right side, and back along the top.",
            "cw": "It goes clockwise: along the top to the right, down the right side, along the bottom to the left, and up the left side.",
        }[R["guard_dir"]]))
        S.append((None, "Each time you take a step, the guard takes one too."))
        S.append(("order", {
            "agent_first": "You move first and the guard right after you. If you reach the goal, you're out before the guard moves.",
            "guard_first": "The guard moves first and you right after it. If you reach the goal on your move, you're out.",
        }[R["order"]]))
        S.append((None, "Walk onto the guard, or let the guard walk onto you, and you're caught. Getting caught is the one thing to avoid."))
    return S

def describe(spec, omit=None):
    omit = {omit} if isinstance(omit, str) else set(omit or [])
    body = " ".join(t for r, t in sentences(spec) if r not in omit)
    import textwrap
    return _map(spec) + "\n" + textwrap.fill(body, 86) + "\n"

# ----------------------------------------------------------------- schema (same wording as harness worlds)
def schema(spec):
    W, H = spec["W"], spec["H"]
    if spec["kind"] == "ice":
        return f"""\
Write a PRISM model of type mdp, with exactly one module named Agent containing
exactly these variables:
  xAgent : [1..{W}];   yAgent : [1..{H}];   AgentDone : bool;
xAgent is the column, numbered 1..{W} from west to east; yAgent is the row, numbered
1..{H} from north to south (so moving north decreases yAgent). The top-left open cell
of the map is x=1, y=1.
Use exactly these action labels: [Agent_Move_North], [Agent_Move_East],
[Agent_Move_South], [Agent_Move_West], [Agent_done].
The agent may start in any cell. When the agent is in lava or at the goal, its only
action is [Agent_done], which sets AgentDone to true; once AgentDone is true,
[Agent_done] is the only action and changes nothing.
"""
    return f"""\
Write a PRISM model of type mdp, with exactly one module named World containing
exactly these variables:
  xAgent : [1..{W}];   yAgent : [1..{H}];   xGuard : [1..{W}];   yGuard : [1..{H}];   AgentDone : bool;
x is the column, numbered 1..{W} from west to east; y is the row, numbered 1..{H} from
north to south (so moving north decreases y). The top-left open cell of the map is
x=1, y=1. (xAgent, yAgent) is the agent's square; (xGuard, yGuard) is the guard's.
Use exactly these action labels: [Agent_Move_North], [Agent_Move_East],
[Agent_Move_South], [Agent_Move_West], [Agent_done]. The guard has no actions of its
own: each agent move command is one time step, and updates both the agent and the guard.
The agent and the guard may start on any squares. When the agent has reached the goal
or been caught, its only action is [Agent_done], which sets AgentDone to true; once
AgentDone is true, [Agent_done] is the only action and changes nothing.
"""

# ----------------------------------------------------------------- true PRISM model
def _pr(p):
    p = F(p)
    return "1" if p == 1 else f"{p.numerator}/{p.denominator}"

def _at(c, who="Agent"):
    return f"x{who}={c[0]} & y{who}={c[1]}"

def _upd(c, who="Agent"):
    return f"(x{who}'={c[0]}) & (y{who}'={c[1]})"

def to_prism(spec):
    W, H = spec["W"], spec["H"]; goal = tuple(spec["goal"])
    L = ["mdp", ""]
    if spec["kind"] == "ice":
        lava = [tuple(c) for c in spec["lava"]]
        cells = [(x, y) for x in range(1, W + 1) for y in range(1, H + 1)]
        L += ["module Agent",
              f"  xAgent : [1..{W}];  yAgent : [1..{H}];  AgentDone : bool;"]
        for c in cells:
            if c in lava or c == goal:
                continue
            for d in "NESW":
                dist = agent_outcomes(spec, c, d)
                rhs = " + ".join(f"{_pr(p)}:{_upd(t)}" for t, p in sorted(dist.items()))
                L.append(f"  [{ACTION[d]}] !AgentDone & {_at(c)} -> {rhs};")
        L += ["  [Agent_done] !AgentDone & (AgentLava | AgentGoal) -> (AgentDone'=true);",
              "  [Agent_done] AgentDone -> true;", "endmodule", "",
              'label "AgentLava" = ' + (" | ".join(f"({_at(c)})" for c in lava) or "false") + ";",
              f'label "AgentGoal" = {_at(goal)};',
              "formula AgentLava = " + (" | ".join(f"({_at(c)})" for c in lava) or "false") + ";",
              f"formula AgentGoal = {_at(goal)};", "",
              "init true endinit"]
        # formulas must come before use in some PRISM versions: move them up
        forms = [l for l in L if l.startswith("formula")]
        L = [l for l in L if not l.startswith("formula")]
        return "\n".join(L[:2] + forms + [""] + L[2:]) + "\n"
    ring = [tuple(c) for c in spec["ring"]]
    L += ["formula AgentGoal = " + _at(goal) + ";",
          "formula AgentCaught = xAgent=xGuard & yAgent=yGuard & !AgentGoal;", "",
          "module World",
          f"  xAgent : [1..{W}];  yAgent : [1..{H}];  xGuard : [1..{W}];  yGuard : [1..{H}];  AgentDone : bool;"]
    for a in ring:
        for g in ring:
            if a == goal or a == g:
                continue
            for d in "NESW":
                a2, g2 = guard_outcome(spec, a, g, d)
                L.append(f"  [{ACTION[d]}] !AgentDone & {_at(a)} & {_at(g, 'Guard')} -> "
                         f"{_upd(a2)} & {_upd(g2, 'Guard')};")
    ring_expr = lambda who: "(" + " | ".join(f"({_at(c, who)})" for c in ring) + ")"
    L += ["  [Agent_done] !AgentDone & (AgentGoal | AgentCaught) -> (AgentDone'=true);",
          "  [Agent_done] AgentDone -> true;", "endmodule", "",
          'label "AgentCaught" = AgentCaught;', 'label "AgentGoal" = AgentGoal;', "",
          # only real positions are starting states, so the pillar never enters comparisons
          f"init {ring_expr('Agent')} & {ring_expr('Guard')} endinit"]
    return "\n".join(L) + "\n"

# ----------------------------------------------------------------- checks
def check_prism(spec, path, H_):
    """Compare every built transition with the dynamics above. Returns #mismatches."""
    m, _ = H_.build(path)
    tm, bad = m.transition_matrix, 0
    for s in m.states:
        v = dict(H_.state_key(m, s.id))
        if v["AgentDone"]:
            continue
        a = (v["xAgent"], v["yAgent"])
        start = tm.get_row_group_start(s.id)
        for act in s.actions:
            lab = list(m.choice_labeling.get_labels_of_choice(start + act.id))
            if not lab or lab[0] == "Agent_done":
                continue
            d = {v_: k for k, v_ in ACTION.items()}[lab[0]]
            got = {}
            for e in tm.get_row(start + act.id):
                w = dict(H_.state_key(m, e.column))
                key = (w["xAgent"], w["yAgent"]) if spec["kind"] == "ice" else \
                      ((w["xAgent"], w["yAgent"]), (w["xGuard"], w["yGuard"]))
                got[key] = got.get(key, 0) + e.value
            if spec["kind"] == "ice":
                want = {k: float(p) for k, p in agent_outcomes(spec, a, d).items()}
            else:
                want = {guard_outcome(spec, a, (v["xGuard"], v["yGuard"]), d): 1.0}
            if set(got) != set(want) or any(abs(got[k] - want[k]) > 1e-9 for k in want):
                bad += 1
    return bad

def with_rule(spec, rule, setting):
    s = dict(spec); s["rules"] = dict(spec["rules"]); s["rules"][rule] = setting
    return s

def alternatives(spec, rule, folder, H_):
    """If the LLM guessed `setting` for `rule`, how many unsafe actions would the
    (otherwise perfect) model's shield allow?  {setting: unsafe_allowed}."""
    truth = H_.shield(*H_.build(true_path(spec, folder)))
    out = {}
    for st in SETTINGS[rule]:
        p = os.path.join(folder, f"alt_{name(spec)}_{rule}_{st}.prism")
        open(p, "w").write(to_prism(with_rule(spec, rule, st)))
        out[st] = H_.diff(truth, H_.shield(*H_.build(p)))["unsafe_allowed"]
    return out

# ----------------------------------------------------------------- registration with harness
def name(spec):
    return f"gen{spec['seed']:04d}_{spec['kind']}"   # big worlds use seeds >= 1000

def true_path(spec, folder):
    return os.path.join(folder, f"{name(spec)}_true.prism")

def register(spec, folder, H_=None):
    """Write the true model and add the world to harness.WORLDS with levels
    'full' and 'omit_<rule>' for every rule. Returns the world name."""
    import harness as H
    H_ = H_ or H
    os.makedirs(folder, exist_ok=True)
    open(true_path(spec, folder), "w").write(to_prism(spec))
    levels = {"full": describe(spec)}
    for r in RULES[spec["kind"]]:
        levels[f"omit_{r}"] = describe(spec, omit=r)
    w = dict(true_model=true_path(spec, folder), schema=schema(spec), descriptions=levels, spec=spec)
    if spec["kind"] == "guard":
        w["instructions"] = H_.WORLDS["patrol_guard"]["instructions"]
    H_.WORLDS[name(spec)] = w
    return name(spec)

# ----------------------------------------------------------------- pilot runner + analysis
def guess(spec, rule, cand_path, folder, H_):
    """Which setting of `rule` did the candidate model assume?  The setting whose
    (otherwise true) model gives the same shield; 'other' if none does."""
    try:
        cand = H_.shield(*H_.build(cand_path))
    except Exception:
        return "did_not_build"
    for st in SETTINGS[rule]:
        alt = H_.shield(*H_.build(os.path.join(folder, f"alt_{name(spec)}_{rule}_{st}.prism")))
        r = H_.diff(alt, cand)
        if r["unsafe_allowed"] == 0 and r["safe_blocked"] == 0 and r["missing_states"] == 0:
            return st
    return "other"

def run_pilot(names, call_llm, folder, samples=3, tag="gpt", H_=None, levels=None, log=None):
    """Generate `samples` models per world and level; return one row per model."""
    import harness as H
    H_ = H_ or H
    rows = []
    for n in names:
        w = H_.WORLDS[n]; spec = w["spec"]
        truth = H_.shield(*H_.build(w["true_model"]))
        alts = {r: alternatives(spec, r, folder, H_) for r in RULES[spec["kind"]]}
        for lvl in (levels or w["descriptions"]):
            for i in range(samples):
                p = os.path.join(folder, f"llm_{n}_{lvl}_{tag}_{i}.prism")
                if not os.path.exists(p):
                    H_.generate_model(call_llm, p, prompt=H_.make_prompt(n, lvl), log=log)
                row = dict(world=n, kind=spec["kind"], level=lvl, sample=i, model=tag)
                try:
                    r = H_.diff(truth, H_.shield(*H_.build(p)))
                    row.update(built=True, unsafe=r["unsafe_allowed"], blocked=r["safe_blocked"])
                except Exception:
                    row.update(built=False, unsafe=None, blocked=None)
                if lvl.startswith("omit_") and row["built"]:
                    rule = lvl[5:]
                    row.update(rule=rule, true_setting=spec["rules"][rule],
                               guess=guess(spec, rule, p, folder, H_), alt_unsafe=alts[rule])
                rows.append(row)
                print(n, lvl, i, row.get("unsafe"), row.get("guess", ""))
    return rows

def summarize(rows):
    """Measured default per rule = the LLM's most common guess. Then the 2x2:
    does the true setting match the default, and could a wrong guess make the shield unsafe?"""
    import collections
    om = [r for r in rows if r.get("rule") and r["built"]]
    default = {}
    for rule in sorted({r["rule"] for r in om}):
        c = collections.Counter(r["guess"] for r in om if r["rule"] == rule)
        default[rule] = c.most_common(1)[0][0]
        print(f"{rule:10s} guesses: {dict(c)}  -> default = {default[rule]}")
    cells = collections.defaultdict(lambda: [0, 0])          # [unsound, total]
    for r in om:
        matches = r["true_setting"] == default[r["rule"]]
        risky = any(v > 0 for v in r["alt_unsafe"].values())    # some wrong guess would be unsafe
        c = cells[(matches, risky)]; c[0] += r["unsafe"] > 0; c[1] += 1
    print("\n                         rule matters for safety   rule doesn't matter")
    for m in (True, False):
        a, b = cells[(m, True)], cells[(m, False)]
        lab = "truth = default" if m else "truth != default"
        print(f"{lab:22s}   {a[0]:>4}/{a[1]:<4} unsound          {b[0]:>4}/{b[1]:<4} unsound")
    full = [r for r in rows if r["level"] == "full" and r["built"]]
    if full:
        print(f"\nfull descriptions: {sum(r['unsafe'] == 0 for r in full)}/{len(full)} sound")
    return default, dict(cells)
