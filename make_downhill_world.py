"""Build the 'downhill ice' world (same bridge, but the ice slopes toward the lava),
export its true PRISM model, and check that model against the real simulator."""
import collections, numpy as np, stormpy
from minigrid.envs.ascii_env import AsciiEnv
from minigrid.core.prism import export_prism
exec(open("harness.py").read())

LAYOUT = ["#######",
          "#A...G#",
          "#.ddd.#",     # d = ice that slopes south (downhill toward the lava)
          "#.VVV.#",
          "#.....#",
          "#######"]
# On ice: intended move with weight 1.0, plus 0.2 extra weight for sliding south.
# Normalised: 5/6 intended direction, 1/6 downhill (moving south is always south).
env = AsciiEnv(layout=LAYOUT, agent_mode="cardinal", slip_forward=1.0, slip_left=0.0,
               slip_right=0.0, tilt_bonus=0.2)
env.reset(seed=0)
open("downhill_true.prism", "w").write(export_prism(env.unwrapped))
print("exported downhill_true.prism")

A = env.unwrapped.actions
acts = {"Agent_Move_North": A.north, "Agent_Move_East": A.east,
        "Agent_Move_South": A.south, "Agent_Move_West": A.west}
prog = stormpy.parse_prism_program("downhill_true.prism")
o = stormpy.BuilderOptions(build_full=True); o.set_build_state_valuations(); o.set_build_choice_labels()
m = stormpy.build_model(prog, options=o); tm = m.transition_matrix
def xy(sid):
    d = dict(state_key(m, sid)); return int(d["xAgent"]), int(d["yAgent"]), bool(d["AgentDone"])
prism = {}
for s in m.states:
    x, y, done = xy(s.id)
    if done: continue
    st = tm.get_row_group_start(s.id)
    for a in s.actions:
        lab = list(m.choice_labeling.get_labels_of_choice(st + a.id))[0]
        if lab in acts:
            prism[(x, y, lab)] = {xy(e.column)[:2]: e.value for e in tm.get_row(st + a.id)}

rng, N, worst, checked, bad = np.random.default_rng(0), 3000, 0.0, 0, []
for (x, y, lab), dist in prism.items():
    cell = env.unwrapped.grid.get(x, y)
    if cell is not None and cell.type in ("lava", "goal"): continue
    counts = collections.Counter()
    for _ in range(N):
        env.reset(seed=int(rng.integers(1e9))); env.unwrapped.agent_pos = (x, y)
        env.step(acts[lab]); counts[tuple(int(v) for v in env.unwrapped.agent_pos)] += 1
    emp = {k: v / N for k, v in counts.items()}
    gap = max(abs(emp.get(k, 0) - dist.get(k, 0)) for k in set(emp) | set(dist))
    checked += 1; worst = max(worst, gap)
    if set(emp) != {k for k, v in dist.items() if v > 0} or gap > 0.04: bad.append((x, y, lab))
print(f"validation: {checked} (cell, move) pairs x {N} simulator steps; "
      f"largest probability gap {worst:.3f}; mismatches: {len(bad)}")
