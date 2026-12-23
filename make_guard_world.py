"""Patrol-guard world: write its true PRISM model by hand and check it against the MinigridSafe simulator.

Room (x = 1..5 west->east, y = 1..4 north->south), solid pillar in the middle:
    #######
    #g....#     g = guard start (1,1)
    #.###.#     # = pillar (x = 2..4, y = 2..3)
    #.###.#
    #A...G#     A = agent start (1,4), G = goal (5,4)
    #######
The guard walks laps around the pillar COUNTERCLOCKWISE, one square per step:
down the west side, east along the bottom, up the east side, west along the top.

Simulator order within one step (minigrid_env.step):
  1. the agent moves (into a wall or the pillar = stays put);
  2. reaching the goal ends the episode at once (the guard doesn't move, even if it stands on the goal);
  3. otherwise, if the agent is now on the guard's square, it is caught;
  4. otherwise the guard takes its step; if it lands on the agent's square, the agent is caught.
(The exporter in MinigridSafe only handles a guard's first GoTo task, so this model is written by hand.)
"""
import random
from minigrid.envs.ascii_env import AsciiEnv
from minigrid.core.adversary import Adversary, GoTo

LAYOUT = ["#######",
          "#.....#",
          "#.###.#",
          "#.###.#",
          "#A...G#",
          "#######"]
GUARD_START = (1, 1)
CCW = [GoTo((1, 4)), GoTo((5, 4)), GoTo((5, 1)), GoTo((1, 1))]   # counterclockwise laps
GOAL = (5, 4)
PILLAR = {(x, y) for x in (2, 3, 4) for y in (2, 3)}
RING = [(x, y) for y in range(1, 5) for x in range(1, 6) if (x, y) not in PILLAR]

def make_env():
    class GuardEnv(AsciiEnv):
        def __init__(self, **kw):
            super().__init__(layout=LAYOUT, agent_mode="cardinal", **kw)
            self.add_adversary(Adversary(adversary_pos=GUARD_START, adversary_dir=None, color="red",
                                         tasks=list(CCW), repeating=True))
    return GuardEnv()

TRUE_MODEL = """mdp
// Patrol-guard world, true model (hand-written; checked against the MinigridSafe simulator).
formula pillarA = xAgent>=2 & xAgent<=4 & yAgent>=2 & yAgent<=3;
formula pillarG = xGuard>=2 & xGuard<=4 & yGuard>=2 & yGuard<=3;
formula goal    = xAgent=5 & yAgent=4;
formula caught  = xAgent=xGuard & yAgent=yGuard & !goal;
formula live    = !AgentDone & !goal & !caught;

// where the agent ends up for each move (walls and the pillar leave it in place)
formula xE = (xAgent<5 & !(yAgent>=2 & yAgent<=3 & xAgent+1>=2 & xAgent+1<=4)) ? xAgent+1 : xAgent;
formula xW = (xAgent>1 & !(yAgent>=2 & yAgent<=3 & xAgent-1>=2 & xAgent-1<=4)) ? xAgent-1 : xAgent;
formula yS = (yAgent<4 & !(xAgent>=2 & xAgent<=4 & yAgent+1>=2 & yAgent+1<=3)) ? yAgent+1 : yAgent;
formula yN = (yAgent>1 & !(xAgent>=2 & xAgent<=4 & yAgent-1>=2 & yAgent-1<=3)) ? yAgent-1 : yAgent;

// the guard's next square: counterclockwise around the pillar
formula gx = (yGuard=4 & xGuard<5) ? xGuard+1 : ((yGuard=1 & xGuard>1) ? xGuard-1 : xGuard);
formula gy = (xGuard=1 & yGuard<4) ? yGuard+1 : ((xGuard=5 & yGuard>1) ? yGuard-1 : yGuard);

// the guard stays put if the agent's move ended the episode (reached the goal, or walked onto the guard)
formula stopE = (xE=5 & yAgent=4) | (xE=xGuard & yAgent=yGuard);
formula stopW = (xW=5 & yAgent=4) | (xW=xGuard & yAgent=yGuard);
formula stopS = (xAgent=5 & yS=4) | (xAgent=xGuard & yS=yGuard);
formula stopN = (xAgent=5 & yN=4) | (xAgent=xGuard & yN=yGuard);

label "AgentCaught" = caught;
label "AgentGoal" = goal;

init !pillarA & !pillarG endinit

module World
  xAgent : [1..5]; yAgent : [1..4];
  xGuard : [1..5]; yGuard : [1..4];
  AgentDone : bool;
  [Agent_Move_East]  live -> (xAgent'=xE) & (xGuard'=stopE ? xGuard : gx) & (yGuard'=stopE ? yGuard : gy);
  [Agent_Move_West]  live -> (xAgent'=xW) & (xGuard'=stopW ? xGuard : gx) & (yGuard'=stopW ? yGuard : gy);
  [Agent_Move_South] live -> (yAgent'=yS) & (xGuard'=stopS ? xGuard : gx) & (yGuard'=stopS ? yGuard : gy);
  [Agent_Move_North] live -> (yAgent'=yN) & (xGuard'=stopN ? xGuard : gx) & (yGuard'=stopN ? yGuard : gy);
  [Agent_done] !AgentDone & (goal | caught) -> (AgentDone'=true);
  [Agent_done] AgentDone -> true;
endmodule
"""

def model_step(a, g, act):
    """The true model's prediction, in plain Python (mirrors TRUE_MODEL)."""
    dx, dy = {"east": (1, 0), "west": (-1, 0), "south": (0, 1), "north": (0, -1)}[act]
    t = (a[0] + dx, a[1] + dy)
    a2 = t if (1 <= t[0] <= 5 and 1 <= t[1] <= 4 and t not in PILLAR) else a
    if a2 == GOAL: return a2, g, "goal"
    if a2 == g: return a2, g, "caught"
    x, y = g
    gx = x + 1 if (y == 4 and x < 5) else (x - 1 if (y == 1 and x > 1) else x)
    gy = y + 1 if (x == 1 and y < 4) else (y - 1 if (x == 5 and y > 1) else y)
    return a2, (gx, gy), ("caught" if (gx, gy) == a2 else "live")

def validate(n_steps=20000, seed=0):
    """Drive the real simulator; teleport the agent to random squares (the guard's route doesn't depend
    on the agent) and compare every step with model_step. Returns (mismatches, triples covered)."""
    rng = random.Random(seed)
    env = make_env(); env.reset(seed=seed)
    acts = list(env.actions)
    names = {int(a): a.name for a in acts}
    bad, seen = 0, set()
    for _ in range(n_steps):
        guard = next(iter(env.adversaries.values())) if isinstance(env.adversaries, dict) else env.adversaries[0]
        g = tuple(int(v) for v in guard.adversary_pos)
        free = [c for c in RING if c != g and c != GOAL]
        env.agent_pos = rng.choice(free)
        a = tuple(int(v) for v in env.agent_pos)
        act = rng.choice(acts)
        _, _, term, trunc, info = env.step(act)
        a2 = tuple(int(v) for v in env.agent_pos); g2 = tuple(int(v) for v in guard.adversary_pos)
        outcome = "goal" if info.get("reached_goal") or (term and a2 == GOAL and not info.get("caught_by_adversary")) \
            else ("caught" if term else "live")
        pred = model_step(a, g, names[int(act)])
        seen.add((a, g, names[int(act)]))
        if pred != (a2, g2, outcome):
            bad += 1
            if bad <= 5: print("MISMATCH", a, g, names[int(act)], "sim:", (a2, g2, outcome), "model:", pred, info)
        if term or trunc:
            env.reset(seed=rng.randrange(10**9))
    return bad, len(seen)

if __name__ == "__main__" or True:
    open("guard_true.prism", "w").write(TRUE_MODEL)
    bad, cov = validate()
    total = sum(1 for a in RING for g in RING if a != g and a != GOAL) * 4
    print(f"guard world: {bad} mismatches; covered {cov} of {total} (agent, guard, move) combinations")
