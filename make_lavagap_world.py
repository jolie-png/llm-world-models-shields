"""Export the LavaGap world's true PRISM model and check it against the real simulator."""
import collections, numpy as np, stormpy, gymnasium as gym, minigrid
from minigrid.core.prism import export_prism
exec(open("harness.py").read())

env = gym.make("MiniGrid-LavaGapS5-v0"); env.reset(seed=0)
open("true.prism", "w").write(export_prism(env.unwrapped))
print("exported true.prism")

A = env.unwrapped.actions
acts = {"Agent_Turn_Left": A.left, "Agent_Turn_Right": A.right, "Agent_Forward": A.forward}
prog = stormpy.parse_prism_program("true.prism")
o = stormpy.BuilderOptions(build_full=True); o.set_build_state_valuations(); o.set_build_choice_labels()
m = stormpy.build_model(prog, options=o); tm = m.transition_matrix
def st(sid):
    d = dict(state_key(m, sid)); return int(d["xAgent"]), int(d["yAgent"]), int(d["viewAgent"]), bool(d["AgentDone"])
prism = {}
for s in m.states:
    x, y, v, done = st(s.id)
    if done: continue
    start = tm.get_row_group_start(s.id)
    for a in s.actions:
        lab = list(m.choice_labeling.get_labels_of_choice(start + a.id))[0]
        if lab in acts:
            prism[(x, y, v, lab)] = {st(e.column)[:3]: e.value for e in tm.get_row(start + a.id)}

rng, N, worst, checked, bad = np.random.default_rng(0), 200, 0.0, 0, []
for (x, y, v, lab), dist in prism.items():
    counts = collections.Counter()
    for _ in range(N):
        env.reset(seed=int(rng.integers(1e9)))
        env.unwrapped.agent_pos = (x, y); env.unwrapped.agent_dir = v
        env.step(acts[lab])
        p = env.unwrapped.agent_pos
        counts[(int(p[0]), int(p[1]), int(env.unwrapped.agent_dir))] += 1
    emp = {k: c / N for k, c in counts.items()}
    gap = max(abs(emp.get(k, 0) - dist.get(k, 0)) for k in set(emp) | set(dist))
    checked += 1; worst = max(worst, gap)
    if set(emp) != {k for k, p in dist.items() if p > 0} or gap > 0.04: bad.append((x, y, v, lab, dist, emp))
print(f"validation: {checked} (cell, direction, action) triples x {N} simulator steps; "
      f"largest probability gap {worst:.3f}; mismatches: {len(bad)}")
for b in bad[:5]: print("  ", b)
