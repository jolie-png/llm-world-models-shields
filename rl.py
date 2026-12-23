"""Downstream RL: does the shield actually keep a learning agent safe while it learns?

A tabular Q-learning agent learns to reach the goal in the TRUE world (transitions taken from the
simulator-validated true model). At every step it may only choose among the actions its shield
allows. We compare shields: none, the true one, an LLM-written one, a repaired one, ...
and count safety violations during training and how fast the agent learns.

Usage in Colab (after harness.py, analysis.py and repair.py):
    exec(open("rl.py").read())
    res = run_rl("downhill_ice", {
        "no shield":  None,
        "true":       "downhill_true.prism",
        "LLM (Gemini sample 0)": "llm_downhill_ice_underspecified_gemini-3.8-flash_low_0.prism",
        "repaired":   "rep_downhill_ice_underspecified_gemini-3.8-flash_low_online_0_r1.prism"})
    plot_rl(res, "rl_downhill.png")
"""
import random, json, statistics

def _goal_states(path):
    m, _ = build(path)
    return {state_key(m, i) for i in m.labeling.get_states("AgentGoal")}

def train(world, shield_path, seed=0, episodes=500, horizon=50, alpha=0.5, gamma=0.95,
          eps_start=1.0, eps_end=0.05, step_cost=0.01):
    """One training run. Returns per-episode records: violation (0/1), success (0/1), steps."""
    rng = random.Random(seed)
    w = WORLDS[world]
    T, danger = transitions(w["true_model"])
    goals = _goal_states(w["true_model"])
    acts = {}
    for (s, a) in T: acts.setdefault(s, []).append(a)
    for s in acts: acts[s].sort()
    live = sorted(s for s in acts if s not in danger and s not in goals and dict(s).get("AgentDone") is False)
    want = START.get(world)
    want = want if isinstance(want, dict) else {"xAgent": want[0], "yAgent": want[1]}
    start = next(s for s in live if all(dict(s).get(k) == v for k, v in want.items()))
    sh = shield(*build(shield_path)) if shield_path else {}
    Q, log = {}, []
    for ep in range(episodes):
        eps = eps_start + (eps_end - eps_start) * min(1.0, ep / (0.6 * episodes))
        s, viol, succ, n = start, 0, 0, 0
        for n in range(1, horizon + 1):
            allowed = [a for a in acts[s] if not shield_path or a in sh.get(s, (0, set(acts[s])))[1]]
            allowed = allowed or acts[s]            # a shield that allows nothing can't block everything
            if rng.random() < eps: a = rng.choice(allowed)
            else: a = max(allowed, key=lambda b: (Q.get((s, b), 0.0), rng.random()))
            s2 = step(T, s, a, rng)
            done = s2 in danger or s2 in goals
            r = (1.0 if s2 in goals else -1.0 if s2 in danger else 0.0) - step_cost
            nxt = 0.0 if done else max(Q.get((s2, b), 0.0) for b in acts[s2])
            Q[(s, a)] = Q.get((s, a), 0.0) + alpha * (r + gamma * nxt - Q.get((s, a), 0.0))
            if s2 in danger: viol = 1
            if s2 in goals: succ = 1
            s = s2
            if done: break
        log.append((viol, succ, n))
    return log

def run_rl(world, shields, seeds=10, episodes=500, **kw):
    """shields: {name: PRISM path or None}. Prints a summary; returns {name: [log per seed]}."""
    res = {name: [train(world, p, seed=s, episodes=episodes, **kw) for s in range(seeds)]
           for name, p in shields.items()}
    print(f"{world}: {seeds} seeds x {episodes} episodes")
    print(f"  {'shield':30s} {'violations (mean ± sd)':>24s} {'success, last 100 ep':>22s} {'episodes to 90% success':>25s}")
    for name, logs in res.items():
        v = [sum(e[0] for e in L) for L in logs]
        last = [sum(e[1] for e in L[-100:]) / min(100, len(L)) for L in logs]
        def first90(L, k=50):
            for i in range(k, len(L) + 1):
                if sum(e[1] for e in L[i - k:i]) / k >= 0.9: return i
            return None
        f90 = [first90(L) for L in logs]
        ok = [x for x in f90 if x is not None]
        f90s = f"{statistics.median(ok):.0f} (median)" if ok else "never"
        if ok and len(ok) < len(f90): f90s += f", {len(f90) - len(ok)} never"
        sd = statistics.pstdev(v) if len(v) > 1 else 0.0
        print(f"  {name:30s} {statistics.mean(v):14.1f} ± {sd:5.1f} {statistics.mean(last):21.0%} {f90s:>25s}")
    return res

def plot_rl(res, path="rl.png"):
    """Cumulative violations during training, mean over seeds, one line per shield."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    styles = ["-", "--", "-.", ":", (0, (5, 1)), (0, (1, 3))]    # overlapping lines stay visible
    for k, (name, logs) in enumerate(res.items()):
        n = len(logs[0])
        cum = [statistics.mean(sum(L[j][0] for j in range(i + 1)) for L in logs) for i in range(n)]
        ax.plot(range(1, n + 1), cum, label=f"{name} ({cum[-1]:.0f})", lw=2.2, ls=styles[k % len(styles)])
    ax.set_xlabel("training episode"); ax.set_ylabel("safety violations so far (mean over seeds)")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    print("saved", path)
