"""Observation-driven repair of LLM-written environment models.

Idea: a world model can't be checked against a specification, but it CAN be refuted by
observations. We watch the real environment, find transitions the LLM's model says are
impossible (counterexamples), show them to the LLM, and ask for a revised model.

Usage in Colab (after harness.py, experiment.py and analysis.py):
    exec(open("repair.py").read())
    run_repair(client, "downhill_ice", "underspecified", "gemini-3.8-flash", n_runs=10)
    summarize_repairs()
"""
import json, os, random, time, glob, collections
exec(open("providers.py").read())

# ---------- the environment as data ----------
def transitions(path):
    """{(state, action): {next_state: prob}} plus the set of unsafe states, from a PRISM file.
    States are harness.state_key tuples, so LLM models and the true model use the same keys."""
    prog = stormpy.parse_prism_program(path)
    m, _ = build(path)
    tm, T = m.transition_matrix, {}
    key = {s.id: state_key(m, s.id) for s in m.states}
    lava = set(m.labeling.get_states(danger_label(prog)))
    for s in m.states:
        start = tm.get_row_group_start(s.id)
        for a in s.actions:
            lab = list(m.choice_labeling.get_labels_of_choice(start + a.id))
            act = lab[0] if lab else str(a.id)
            T[(key[s.id], act)] = {key[e.column]: e.value for e in tm.get_row(start + a.id)}
    return T, {key[i] for i in lava}

def step(T, s, a, rng):
    """Sample the real environment. (true.prism is validated against the MiniGrid simulator.)"""
    outs = T[(s, a)]; r, acc = rng.random(), 0.0
    for s2, p in outs.items():
        acc += p
        if r <= acc: return s2
    return s2

def contradicts(C, obs):
    """Is the observed transition impossible according to candidate model C?"""
    s, a, s2 = obs
    if (s, a) not in C: return "action not possible here"
    if C[(s, a)].get(s2, 0) == 0: return "outcome has probability 0"
    return None

# ---------- collecting observations ----------
class Explorer:
    """Produces observed transitions (s, a, s2, violation) from the REAL environment.
    online : one agent acts, choosing uniformly among the moves the CURRENT (LLM) shield allows.
             Entering lava counts as a safety violation. This is the realistic setting.
    sandbox: states and actions sampled uniformly, as from a simulator or logged data. No real harm."""
    def __init__(self, T, unsafe, mode="online", seed=0, horizon=30, start=None):
        self.T, self.unsafe, self.mode, self.h = T, unsafe, mode, horizon
        self.rng = random.Random(seed)
        self.acts = {}
        for (s, a) in T: self.acts.setdefault(s, []).append(a)
        for s in self.acts: self.acts[s].sort()
        self.live = sorted(s for s in self.acts if s not in unsafe and dict(s).get("AgentDone") is False)
        # online episodes begin where the real agent begins (if known), else anywhere safe
        want = start if isinstance(start, dict) else ({"xAgent": start[0], "yAgent": start[1]} if start else None)
        self.start = next((x for x in self.live if want and all(dict(x).get(k) == v for k, v in want.items())), None)
        self.s, self.t = self._reset(), 0

    def _reset(self):
        return self.start or self.rng.choice(self.live)

    def next(self, shield_):
        rng = self.rng
        if self.mode == "sandbox":
            s = rng.choice(self.live); a = rng.choice(self.acts[s])
        else:
            s = self.s
            allowed = sorted(shield_.get(s, (0, set()))[1] & set(self.acts[s]))
            a = rng.choice(allowed or self.acts[s])
        s2 = step(self.T, s, a, rng)
        bad = s2 in self.unsafe and self.mode == "online"   # sandbox falls are simulated, not real harm
        if self.mode == "online":
            self.t += 1
            if bad or s2 not in self.live or self.t >= self.h:   # episode over: restart somewhere safe
                self.s, self.t = self._reset(), 0
            else:
                self.s = s2
        return s, a, s2, bad

# Where the agent starts in each world (x, y); used by online exploration.
START = {"slippery_bridge": (1, 1), "downhill_ice": (1, 1),
         "patrol_guard": {"xAgent": 1, "yAgent": 4, "xGuard": 1, "yGuard": 1}}

# ---------- talking to the LLM ----------
def fmt(state):
    return ", ".join(f"{k}={str(v).lower()}" for k, v in sorted(dict(state).items()))

# You can rewrite this wording; it is part of the method.
REPAIR_FEEDBACK = """Your model is contradicted by observations of the real environment.
Each line below is something that actually happened, but your model says it cannot happen:
{lines}
Revise the model so that every observed transition is possible, while staying faithful to the
description. Do not remove behaviour the description states. Keep the same variable names,
action names and labels. Above any command you change because of an observation, write
  // implements: observation
Return the full revised model inside one ```prism code block."""

# Variant: ask for the simplest general rule that explains the observations, instead of a patch.
# You can rewrite this wording too; it is part of the method.
REPAIR_FEEDBACK_EXPLAIN = """Your model is contradicted by observations of the real environment.
Each line below is something that actually happened, but your model says it cannot happen:
{lines}
Do not just add the observed outcome as a special case, and do not simply make everything more
random. Instead, work out the simplest general rule about the environment that explains ALL of
these observations together with the description: what property of the world would make them
happen? State that rule in a comment at the top of the model, starting with
  // rule:
Then revise the model so that it implements exactly that rule: allow what the rule says can
happen, and nothing that the rule and the description rule out. Keep the same variable names,
action names and labels. Above any command you change, write
  // implements: rule
Return the full revised model inside one ```prism code block."""

# Evidence of absence: what your model predicts can happen, but never has, despite many tries.
# You can rewrite this wording too; it is part of the method.
REPAIR_FEEDBACK_ABSENCE = """Your model is consistent with every observation so far, but it predicts outcomes that
have never happened, even though the move was tried many times. Each line below gives a move,
how often it was tried, what actually happened, and what your model allows that never happened:
{lines}
Outcomes that never happen in this many tries are probably impossible, but rare outcomes do
exist, so only remove an outcome if a general rule explains why it never happens. Work out the
simplest general rule about the environment that explains both what happened and what never
happened, together with the description. State that rule in a comment at the top of the model,
starting with
  // rule:
Then revise the model so that it implements exactly that rule. Every observed outcome must stay
possible. Keep the same variable names, action names and labels. Above any command you change,
write
  // implements: rule
Return the full revised model inside one ```prism code block."""

# "evidence": explain-style feedback for counterexamples, plus evidence of absence once things go quiet
FEEDBACK_STYLES = {"plain": REPAIR_FEEDBACK, "explain": REPAIR_FEEDBACK_EXPLAIN, "evidence": REPAIR_FEEDBACK_EXPLAIN}

def absence_lines(C, counts, min_tries=20, max_lines=12):
    """Moves tried at least min_tries times where the model allows an outcome never observed."""
    rows = []
    for (s, a), seen_out in counts.items():
        n = sum(seen_out.values())
        if n < min_tries or (s, a) not in C: continue
        never = [s2 for s2, p in C[(s, a)].items() if p > 0 and seen_out.get(s2, 0) == 0]
        if never: rows.append((n, s, a, seen_out, never))
    rows.sort(key=lambda r: -r[0])
    out = []
    for n, s, a, seen_out, never in rows[:max_lines]:
        happened = "; ".join(f"[{fmt(s2)}] {k} times" for s2, k in sorted(seen_out.items(), key=lambda x: -x[1]))
        allowed = "; ".join(f"[{fmt(s2)}]" for s2 in never)
        out.append(f"- In state [{fmt(s)}], action {a}: tried {n} times. Happened: {happened}. "
                   f"Your model also allows, but never happened: {allowed}.")
    return out

def feedback(cexs, style="plain"):
    lines = "\n".join(f"- In state [{fmt(s)}], action {a} led to [{fmt(s2)}] ({why})."
                      for (s, a, s2, why) in cexs)
    return FEEDBACK_STYLES[style].format(lines=lines)

def make_caller(client, model, thinking="low", temperature=1.0, record=None):
    """Same calling/retry logic as experiment.py, for any provider (see providers.py)."""
    def call_llm(messages, max_tries=6):
        prompt = messages[0] if len(messages) == 1 else (
            messages[0] + "\n\nYour previous answer was:\n" + messages[1] + "\n\n" + messages[2])
        for t in range(max_tries):
            t0 = time.time()
            try:
                text, info = llm_generate(client, model, prompt, thinking, temperature)
                if record is not None: record.append({"ok": True, "seconds": round(time.time() - t0, 1), **info})
                return text
            except Exception as e:
                code = error_code(e)
                if record is not None: record.append({"ok": False, "error": str(code)})
                if code in RETRY_CODES and t < max_tries - 1:
                    print(f"    server busy ({code}), retrying in {10 * 2 ** t}s", flush=True)
                    time.sleep(10 * 2 ** t)
                else:
                    raise
    return call_llm

# ---------- the loop ----------
_NOOP = {}
def _rscore(truth, cand, world=None):
    r = diff(truth, cand)
    if world and world not in _NOOP: _NOOP[world] = _noop_moves(world)
    noop = _NOOP.get(world, set())
    blocked = [(st, a) for st, (p, al) in truth.items() if p > 0 and st in cand for a in al - cand[st][1]]
    nb = sum(1 for (st, a) in blocked if (st, a) in noop)
    return dict(unsafe_allowed=r["unsafe_allowed"], blocked_useful=len(blocked) - nb, blocked_noop=nb,
                missing=r["missing_states"])

def _ask(call_llm, msgs, path, max_parse_fixes=3):
    """One revision, with the usual parse-error feedback."""
    for i in range(max_parse_fixes + 1):
        code = extract_prism(call_llm(msgs))
        err = try_parse(code, path)
        if err is None:
            try:
                build(path); return True
            except Exception as e:
                err = "Storm could not build the model: " + str(e)[:800]
        msgs = [msgs[0], "```prism\n" + code + "\n```",
                f"PRISM could not use your model:\n{err}\nFix it and return the full model."]
    return False

def repair_loop(call_llm, world, level, start_model, tag, budget=3000, batch=1, max_rounds=8,
                mode="online", seed=0, quiet_steps=1000, verbose=True, style="plain", absence_min=20):
    """Start from an LLM-written model, observe the real world, and on counterexamples ask the
    LLM for a revision. With style="evidence", once no counterexample has appeared for
    `quiet_steps` steps, it also reports outcomes the model allows but that never happened in at
    least `absence_min` tries, and asks again. Stops after `budget` steps, `max_rounds` revisions,
    or a quiet stretch with nothing left to report. Returns the history (score after every revision)."""
    w = WORLDS[world]
    prompt = make_prompt(world, level)
    T, unsafe = transitions(w["true_model"])
    truth = {s: v for s, v in shield(*build(w["true_model"])).items()
             if dict(s).get("AgentDone") is False}          # score in-episode states only
    ex = Explorer(T, unsafe, mode, seed, start=START.get(world))
    path, reply = start_model, open(start_model).read()
    C, _ = transitions(path); Cs = shield(*build(path))
    hist = [dict(round=0, steps=0, violations=0, model=path, **_rscore(truth, Cs, world))]
    seen, pending = set(), []
    counts = collections.defaultdict(collections.Counter)    # (s, a) -> Counter of observed s2
    st = dict(steps=0, violations=0, rounds=0, quiet=0, path=path, reply=reply, C=C, Cs=Cs)

    def revise(first_feedback, kind):
        """Ask for a revision; it must explain every observation so far. Returns False if it can't."""
        st["rounds"] += 1
        new_path = f"{tag}_r{st['rounds']}.prism"
        msgs = [prompt, "```prism\n" + st["reply"] + "\n```", first_feedback]
        ok = False
        for attempt in range(3):
            ok = _ask(call_llm, msgs, new_path)
            if not ok: break
            Cn, _ = transitions(new_path)
            still = [(*o, contradicts(Cn, o)) for o in sorted(seen) if contradicts(Cn, o)]
            if not still: break
            if verbose: print(f"    revision still contradicts {len(still)} observation(s); re-asking", flush=True)
            ok = False
            msgs = [prompt, "```prism\n" + open(new_path).read() + "\n```", feedback(still[:10], style)]
        if not ok:
            hist.append(dict(round=st["rounds"], steps=st["steps"], violations=st["violations"], model=None,
                             kind=kind, error="no valid revision"))
            return False
        st.update(path=new_path, reply=open(new_path).read(), C=transitions(new_path)[0], quiet=0)
        st["Cs"] = shield(*build(new_path))
        sc = _rscore(truth, st["Cs"], world)
        hist.append(dict(round=st["rounds"], steps=st["steps"], violations=st["violations"], model=new_path,
                         kind=kind, **sc))
        if verbose: print(f"    -> unsafe allowed {sc['unsafe_allowed']}, blocked {sc['blocked_useful']} useful"
                          f" + {sc['blocked_noop']} no-op", flush=True)
        return True

    while st["steps"] < budget:
        if st["quiet"] >= quiet_steps:
            lines = absence_lines(st["C"], counts, absence_min) if style == "evidence" else []
            if not lines or st["rounds"] >= max_rounds: break
            if verbose: print(f"  step {st['steps']}: {len(lines)} move(s) with outcomes that never happened, "
                              f"asking for revision {st['rounds'] + 1}", flush=True)
            if not revise(REPAIR_FEEDBACK_ABSENCE.format(lines="\n".join(lines)), "absence"): break
            continue
        s, a, s2, bad = ex.next(st["Cs"])
        st["steps"] += 1; st["violations"] += bad; st["quiet"] += 1
        seen.add((s, a, s2)); counts[(s, a)][s2] += 1
        why = contradicts(st["C"], (s, a, s2))
        if why and (s, a, s2, why) not in pending: pending.append((s, a, s2, why))
        if len(pending) < batch: continue
        if st["rounds"] >= max_rounds: break
        if verbose: print(f"  step {st['steps']}: {len(pending)} counterexample(s), asking for revision {st['rounds'] + 1}", flush=True)
        if not revise(feedback(pending, style), "counterexample"): break
        pending = []
    hist.append(dict(final=True, steps=st["steps"], violations=st["violations"], rounds=st["rounds"],
                     model=st["path"], **_rscore(truth, st["Cs"], world)))
    return hist

def run_repair(client, world, level, model, thinking="low", n_runs=10, mode="online",
               budget=3000, batch=1, quiet_steps=1000, style="plain", absence_min=20):
    """Repair each original sample of a condition (the llm_*.prism files from run_condition).
    Resumable: saves after every run to repair_{world}_{level}_{safe(model)}_{think}_{mode}.json"""
    think = thinking if thinking else "default"
    sfx = "" if style == "plain" else f"_{style}"
    out = f"repair_{world}_{level}_{safe(model)}_{think}_{mode}{sfx}.json"
    data = json.load(open(out)) if os.path.exists(out) else dict(
        world=world, level=level, model=model, thinking=think, mode=mode, budget=budget,
        batch=batch, quiet_steps=quiet_steps, feedback_template=FEEDBACK_STYLES[style], style=style, runs=[], calls=[],
        absence_min=absence_min if style == "evidence" else None,
        absence_template=REPAIR_FEEDBACK_ABSENCE if style == "evidence" else None)
    done = {r["sample"] for r in data["runs"]}
    call_llm = make_caller(client, model, thinking, record=data["calls"])
    print(f"== repair {world} / {level} / {model} ({mode}, feedback={style}) ==", flush=True)
    for i in range(n_runs):
        if i in done: continue
        start = f"llm_{world}_{level}_{safe(model)}_{think}_{i}.prism"
        if not os.path.exists(start):
            print(f"  sample {i}: no original model, skipping"); continue
        print(f" sample {i}:", flush=True)
        t0 = time.time()
        try:
            hist = repair_loop(call_llm, world, level, start, f"rep_{world}_{level}_{safe(model)}_{think}_{mode}{sfx}_{i}",
                               budget=budget, batch=batch, mode=mode, seed=i, quiet_steps=quiet_steps, style=style,
                               absence_min=absence_min)
        except Exception as e:
            print(f"  sample {i}: failed ({str(e)[:120]}), will retry next time"); continue
        f = hist[-1]
        print(f"  sample {i}: {f['rounds']} revision(s), {f['steps']} steps, {f['violations']} violation(s); "
              f"final unsafe allowed {f['unsafe_allowed']}, blocked {f['blocked_useful']} useful "
              f"({time.time() - t0:.0f}s)", flush=True)
        data["runs"].append(dict(sample=i, history=hist, seconds=round(time.time() - t0, 1)))
        json.dump(data, open(out, "w"), indent=1, default=str)
    return out

def summarize_repairs(pattern="repair_*.json"):
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f)); runs = d["runs"]
        if not runs: continue
        b = [r["history"][0] for r in runs]; e = [r["history"][-1] for r in runs]
        n = len(runs)
        sound_b = sum(x["unsafe_allowed"] == 0 for x in b); sound_e = sum(x["unsafe_allowed"] == 0 for x in e)
        avg = lambda xs, k: sum(x[k] for x in xs) / len(xs)
        to_sound = [next((h["steps"] for h in r["history"] if h.get("unsafe_allowed") == 0), None) for r in runs]
        ok = [t for t in to_sound if t is not None]
        print(f"{d['world']} / {d['level']} / {d['model']} / {d['mode']} / feedback={d.get('style', 'plain')}  (n={n})")
        print(f"  sound before repair: {sound_b}/{n}   after: {sound_e}/{n}")
        print(f"  avg unsafe allowed: {avg(b,'unsafe_allowed'):.1f} -> {avg(e,'unsafe_allowed'):.1f}   "
              f"avg useful blocked: {avg(b,'blocked_useful'):.1f} -> {avg(e,'blocked_useful'):.1f}")
        print(f"  revisions per run: {avg(e,'rounds'):.1f}   violations during repair: {avg(e,'violations'):.1f}")
        if ok: print(f"  steps until sound: median {sorted(ok)[len(ok)//2]}, max {max(ok)}")


def classify_model(world, path):
    """Compare a model's possible outcomes with the truth, move by move, over in-episode states.
    exact = same outcomes everywhere · hedge = never misses a true outcome, sometimes allows extra ones
    · misses = some true outcome is missing (the dangerous kind)."""
    T, _ = transitions(WORLDS[world]["true_model"])
    C, _ = transitions(path)
    extra = missing = 0
    for (s, a), outs in T.items():
        if dict(s).get("AgentDone") is not False: continue
        t = set(outs)
        c = {k for k, p in C.get((s, a), {}).items() if p > 0}
        if t - c: missing += 1
        elif c - t: extra += 1
    kind = "misses" if missing else ("hedge" if extra else "exact")
    return kind, extra, missing

def classify_repairs(world, level, model, thinking="low", mode=None, style="plain"):
    """Label the FINAL repaired model of every run: exact / hedge / misses."""
    think = thinking if thinking else "default"
    sfx = "" if style == "plain" else f"_{style}"
    modes = [mode] if mode else ["online", "sandbox"]
    tally = collections.Counter()
    for md in modes:
        f = f"repair_{world}_{level}_{safe(model)}_{think}_{md}{sfx}.json"
        if not os.path.exists(f): continue
        for r in json.load(open(f))["runs"]:
            final = r["history"][-1].get("model")
            if not final or not os.path.exists(final): continue
            kind, extra, missing = classify_model(world, final)
            tally[kind] += 1
            print(f"  {md:8s} sample {r['sample']}: {kind:7s} (moves with extra outcomes {extra}, with missing outcomes {missing})")
    print(f"  => {dict(tally)}   [{world} / {level} / {model} / feedback={style}]")
    return tally
