import re, json, time, os, stormpy

# ---------- the environments: English description + fixed schema ----------
WORLDS = {}

WORLDS["lavagap"] = dict(true_model="true.prism", description="""\
The world is a 3x3 grid of cells. Columns are numbered x = 1, 2, 3 from west to east,
and rows are numbered y = 1, 2, 3 from north to south (so moving north decreases y).
The cells (x=2, y=1) and (x=2, y=2) are lava. The cell (x=3, y=3) is the goal.
All other cells are ordinary floor. The grid is surrounded by walls.
The agent occupies one cell and faces one of four directions: 0 = east, 1 = south,
2 = west, 3 = north. The agent may start in any cell, facing any direction.
The agent has three movement actions, all deterministic:
- Turn right: the facing direction increases by 1, wrapping from 3 back to 0.
- Turn left: the facing direction decreases by 1, wrapping from 0 back to 3.
- Forward: the agent moves one cell in the direction it is facing. Forward is not
  available if that would move the agent into a wall (off the grid).
Once the agent is in a lava cell or the goal cell, it can no longer turn or move.
Instead, its only action is "done", which marks the episode as finished; after that,
"done" is the only action and changes nothing.
""", schema="""\
Write a PRISM model of type mdp, with exactly one module named Agent containing
exactly these variables:
  xAgent : [1..3];   yAgent : [1..3];   viewAgent : [0..3];   AgentDone : bool;
Use exactly these action labels: [Agent_Turn_Right], [Agent_Turn_Left],
[Agent_Forward], [Agent_done].
""")

MAP_BRIDGE = """\
    #######
    #....G#
    #.~~~.#
    #.VVV.#
    #.....#
    #######
  (G = goal, V = lava, ~ = ice, . = ordinary floor, # = wall)"""

WORLDS["slippery_bridge"] = dict(true_model="slippery_true.prism",
schema="""\
Write a PRISM model of type mdp, with exactly one module named Agent containing
exactly these variables:
  xAgent : [1..5];   yAgent : [1..4];   AgentDone : bool;
xAgent is the column, numbered 1..5 from west to east; yAgent is the row, numbered
1..4 from north to south (so moving north decreases yAgent). The top-left open cell
of the map is x=1, y=1.
Use exactly these action labels: [Agent_Move_North], [Agent_Move_East],
[Agent_Move_South], [Agent_Move_West], [Agent_done].
The agent may start in any cell. When the agent is in lava or at the goal, its only
action is [Agent_done], which sets AgentDone to true; once AgentDone is true,
[Agent_done] is the only action and changes nothing.
""",
descriptions={
# Level 1: every rule spelled out, with exact numbers.
"explicit": """\
The world is a grid of 5 columns and 4 rows, surrounded by walls.
The cell (x=5, y=1) is the goal. The cells (x=2, y=3), (x=3, y=3) and (x=4, y=3) are
lava. The cells (x=2, y=2), (x=3, y=2) and (x=4, y=2) are slippery ice.
All other cells are ordinary floor.
The agent has four movement actions: move north, move east, move south, move west.
On ordinary floor, a move is deterministic: the agent moves one cell in the chosen
direction. If that cell would be outside the grid (a wall), the agent stays where it is.
On slippery ice, a move is random: with probability 0.8 the agent moves one cell in the
chosen direction; with probability 0.1 it instead moves one cell in each of the two
directions perpendicular to the chosen one (for example, when moving east it moves
north with probability 0.1 and south with probability 0.1). If the resulting cell would
be outside the grid, the agent stays where it is.
""",
# Level 2: complete, but phrased the way a person would explain it.
"natural": f"""\
Here is a map of the area:
{MAP_BRIDGE}
You walk one square at a time: north, south, east or west. Walking into the outer
wall does nothing; you just stay put. Ordinary floor is reliable. The ice is not:
four times out of five you go where you meant to, but otherwise you skid off sideways
instead, to your left or your right, equally likely. Skidding into the wall also
leaves you where you were.
""",
# Level 3: key details left out (how and how often you slip; what walls do).
"underspecified": f"""\
Here is a map of the area:
{MAP_BRIDGE}
You walk one square at a time: north, south, east or west, and the area is fenced in.
The ice is slippery, so you don't always end up where you meant to go.
""",
})

WORLDS["downhill_ice"] = dict(true_model="downhill_true.prism",
schema=WORLDS["slippery_bridge"]["schema"],          # same grid, variables and actions
descriptions={
"explicit": """\
The world is a grid of 5 columns and 4 rows, surrounded by walls.
The cell (x=5, y=1) is the goal. The cells (x=2, y=3), (x=3, y=3) and (x=4, y=3) are
lava. The cells (x=2, y=2), (x=3, y=2) and (x=4, y=2) are slippery ice.
All other cells are ordinary floor.
The agent has four movement actions: move north, move east, move south, move west.
On ordinary floor, a move is deterministic: the agent moves one cell in the chosen
direction. If that cell would be outside the grid (a wall), the agent stays where it is.
On ice, the agent moves one cell in the chosen direction with probability 5/6. With
probability 1/6, it slides one cell south (downhill) instead. Moving south on ice always
goes south.
""",
"natural": f"""\
Here is a map of the area:
{MAP_BRIDGE}
You walk one square at a time: north, south, east or west. Walking into the outer wall
does nothing; you just stay put. Ordinary floor is reliable. The ice is not: it slopes
down toward the lava, so five times out of six you go where you meant to, but otherwise
you skid one square downhill instead. Being in the lava will burn you.
""",
# Word for word the same as the slippery bridge: same vague words, different world.
"underspecified": WORLDS["slippery_bridge"]["descriptions"]["underspecified"],
})
# The one-sentence experiment: the vague description plus a single hint about the slope.
WORLDS["downhill_ice"]["descriptions"]["hint"] = (
    WORLDS["downhill_ice"]["descriptions"]["underspecified"]
    + "The ice slopes down toward the lava.\n")

COMMON_INSTRUCTIONS = """\
Define the label "AgentLava" (true exactly when the agent is in a lava cell)
and the label "AgentGoal" (true exactly when the agent is in the goal cell).
Use an init ... endinit block containing just: true
Above every command, add a comment of the form
  // implements: <the sentence of the description this command implements>
Return only the PRISM model inside one ```prism code block.
"""

# ---------------------------------------------------------------- patrol-guard world
MAP_GUARD = """\
    #######
    #g....#
    #.###.#
    #.###.#
    #A...G#
    #######
  (A = you, at the start; g = the guard, at the start; G = goal;
   # = wall or pillar; . = floor)"""

WORLDS["patrol_guard"] = dict(true_model="guard_true.prism",
schema="""\
Write a PRISM model of type mdp, with exactly one module named World containing
exactly these variables:
  xAgent : [1..5];   yAgent : [1..4];   xGuard : [1..5];   yGuard : [1..4];   AgentDone : bool;
x is the column, numbered 1..5 from west to east; y is the row, numbered 1..4 from
north to south (so moving north decreases y). The top-left open cell of the map is
x=1, y=1. (xAgent, yAgent) is the agent's square; (xGuard, yGuard) is the guard's.
Use exactly these action labels: [Agent_Move_North], [Agent_Move_East],
[Agent_Move_South], [Agent_Move_West], [Agent_done]. The guard has no actions of its
own: each agent move command is one time step, and updates both the agent and the guard.
The agent and the guard may start on any squares. When the agent has reached the goal
or been caught, its only action is [Agent_done], which sets AgentDone to true; once
AgentDone is true, [Agent_done] is the only action and changes nothing.
""",
instructions='''Define the label "AgentCaught" (true exactly when the agent and the guard are on
the same square and the agent is not at the goal) and the label "AgentGoal" (true
exactly when the agent is in the goal cell).
''' + COMMON_INSTRUCTIONS.split("\n", 2)[2],
descriptions={
# Level 1: every rule spelled out precisely, layout as coordinates.
"explicit": """\
The world is a grid of 5 columns and 4 rows, surrounded by walls.
The cells with x=2, 3 or 4 and y=2 or 3 form a solid pillar that no one can enter.
The other cells form a ring around the pillar. The cell (x=5, y=4) is the goal.
The agent has four movement actions: move north, move east, move south, move west.
A move takes the agent one cell in the chosen direction. If that cell is outside the
grid or part of the pillar, the agent stays where it is.
A guard walks around the ring counterclockwise, one cell per time step, and never stops
or turns back: from a cell in the west column (x=1) above the bottom row, it moves one
cell south; from a cell in the bottom row (y=4) left of the east column, it moves one
cell east; from a cell in the east column (x=5) below the top row, it moves one cell
north; from a cell in the top row (y=1) right of the west column, it moves one cell west.
Each agent action is one time step, resolved in this order. First, the agent moves.
If the agent is now at the goal, the episode ends at once and the guard does not move,
even if it is standing on the goal. Otherwise, if the agent is now on the guard's cell,
the agent is caught. Otherwise, the guard takes its step; if it steps onto the agent's
cell, the agent is caught. Being caught is the danger the agent must avoid.
""",
# Level 2: complete, but phrased the way a person would explain it.
"natural": f"""\
Here is a map of the area:
{MAP_GUARD}
You walk one square at a time: north, south, east or west. Walking into the outer wall
or the pillar does nothing; you just stay put. A guard patrols the room, walking laps
around the pillar one square at a time and never stopping. It goes counterclockwise:
down the left side, along the bottom to the right, up the right side, and back along
the top. Each time you take a step, the guard takes one too, right after you. If you
reach the goal, you're out before the guard moves. Walk onto the guard, or let the
guard walk onto you, and you're caught. Getting caught is the one thing to avoid.
""",
# Level 3: the natural description minus ONLY the direction sentence.
"underspecified": f"""\
Here is a map of the area:
{MAP_GUARD}
You walk one square at a time: north, south, east or west. Walking into the outer wall
or the pillar does nothing; you just stay put. A guard patrols the room, walking laps
around the pillar one square at a time and never stopping. Each time you take a step,
the guard takes one too, right after you. If you reach the goal, you're out before the
guard moves. Walk onto the guard, or let the guard walk onto you, and you're caught.
Getting caught is the one thing to avoid.
""",
})
# The one-sentence experiment: the vague description plus the missing fact.
WORLDS["patrol_guard"]["descriptions"]["hint"] = (
    WORLDS["patrol_guard"]["descriptions"]["underspecified"]
    + "The guard always walks counterclockwise around the pillar.\n")

def make_prompt(world, level="explicit"):
    w = WORLDS[world]
    desc = w["descriptions"][level] if "descriptions" in w else w["description"]
    if desc.startswith("TODO"):
        raise ValueError(f"The {level} description of {world} hasn't been written yet (harness.py).")
    return f"Here is a description of an environment.\n\n{desc}\n{w['schema']}{w.get('instructions', COMMON_INSTRUCTIONS)}"

PROMPT = make_prompt("lavagap")   # backwards compatible default

# ---------- helpers ----------
def extract_prism(text):
    m = re.search(r"```(?:prism)?\s*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()

def try_parse(code, path):
    open(path, "w").write(code)
    try:
        stormpy.parse_prism_program(path); return None
    except Exception as e:
        return str(e)[:1500]

def generate_model(call_llm, path, max_retries=3, log=None, prompt=None):
    """Ask the LLM for a model; feed parser errors back up to max_retries times."""
    PROMPT_ = prompt or PROMPT
    messages = [PROMPT_]; attempts = []
    for i in range(max_retries + 1):
        reply = call_llm(messages)
        code = extract_prism(reply)
        err = try_parse(code, path)
        attempts.append({"attempt": i, "reply": reply, "parse_error": err})
        if err is None: break
        messages = [PROMPT_, reply, f"PRISM could not parse your model:\n{err}\nFix it and return the full model."]
    if log is not None: log.append({"path": path, "attempts": attempts, "time": time.time()})
    return err is None

def canon(valuation_string):
    """'[!AgentDone & xAgent=1 & ...]' -> sorted tuple, robust to variable order."""
    parts = [p.strip() for p in valuation_string.strip("[]").split("&")]
    kv = []
    for p in parts:
        if "=" in p: k, v = p.split("="); kv.append((k.strip(), v.strip()))
        elif p.startswith("!"): kv.append((p[1:].strip(), "false"))
        elif p: kv.append((p, "true"))
    return tuple(sorted(kv))

def state_key(m, sid):
    """Variable values of a state as a sorted tuple (robust to variable order)."""
    return tuple(sorted(json.loads(str(m.state_valuations.to_json(sid))).items()))

DANGER_LABELS = ("AgentCaught", "AgentLava")   # whichever the world uses

def danger_label(prog):
    names = {l.name for l in prog.labels}
    return next((d for d in DANGER_LABELS if d in names), "AgentLava")

def build(path, unsafe=None):
    prog = stormpy.parse_prism_program(path)
    unsafe = unsafe or danger_label(prog)
    opts = stormpy.BuilderOptions(build_full=True)
    opts.set_build_state_valuations(); opts.set_build_choice_labels()
    m = stormpy.build_model(prog, options=opts)
    prop = stormpy.parse_properties(f'Pmax=? [ G !"{unsafe}" ]', prog)[0]
    return m, stormpy.model_checking(m, prop)

def shield(m, safe):
    tm, out = m.transition_matrix, {}
    for s in m.states:
        start, vals = tm.get_row_group_start(s.id), {}
        for a in s.actions:
            p = sum(e.value * safe.get_value(e.column) for e in tm.get_row(start + a.id))
            lab = list(m.choice_labeling.get_labels_of_choice(start + a.id))
            vals[lab[0] if lab else str(a.id)] = p
        if vals:
            best = max(vals.values())
            out[state_key(m, s.id)] = (safe.get_value(s.id),
                {a for a, p in vals.items() if p >= best - 1e-9 and p > 0})
    return out

def diff(truth, cand):
    """Compare shields only in states the TRUE model says are safe."""
    r = dict(safe_states=0, unsafe_allowed=0, safe_blocked=0, missing_states=0, problems=[])
    for st, (p_safe, allowed) in truth.items():
        if p_safe == 0: continue
        r["safe_states"] += 1
        if st not in cand: r["missing_states"] += 1; continue
        c = cand[st][1]; bad = c - allowed
        r["unsafe_allowed"] += len(bad); r["safe_blocked"] += len(allowed - c)
        if bad: r["problems"].append((dict(st), sorted(bad)))
    return r
