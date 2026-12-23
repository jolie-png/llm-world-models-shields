"""Extra experiments: omission sweep, 'allow every possibility' prompt, implements-comment check."""
import re, json, glob, os

SWEEP_WORLDS = ["downhill_ice", "patrol_guard"]
HEDGE_LINE = ("If the description does not say exactly how something happens, your model must allow "
              "every outcome that the description does not rule out.")


def sentences(text):
    return re.split(r'(?<=[.!?])\s+(?=[A-Z])', " ".join(text.split()))


def add_levels():
    out = {}
    for w in SWEEP_WORLDS:
        d = WORLDS[w]["descriptions"]
        s = sentences(d["explicit"])
        d["omitnone"] = "\n".join(s) + "\n"
        for i in range(len(s)):
            d[f"omit{i}"] = "\n".join(x for j, x in enumerate(s) if j != i) + "\n"
        d["hedge"] = d["underspecified"] + HEDGE_LINE + "\n"
        out[w] = s
    return out


def _sound(f):
    res = [r for r in json.load(open(f))["results"] if r.get("parsed") and "unsafe_allowed" in r]
    return res, sum(r["unsafe_allowed"] == 0 for r in res)


def sweep_summary(model="gpt-6.2-sol", think="low"):
    sents = add_levels()
    for w in SWEEP_WORLDS:
        print(f"\n== {w}: explicit description with ONE sentence removed ({model}) ==")
        rows = [("none", "(nothing removed - control)")] + [(str(i), s) for i, s in enumerate(sents[w])]
        for tag, s in rows:
            f = f"run_{w}_omit{tag}_{safe(model)}_{think}.json"
            if not os.path.exists(f):
                print(f"  omit {tag:>4}: not run"); continue
            res, sound = _sound(f)
            worst = max((r["unsafe_allowed"] for r in res), default=0)
            blocked = sum(r.get("safe_blocked", 0) for r in res) / max(len(res), 1)
            flag = "   <-- UNSOUND" if sound < len(res) else ""
            print(f"  omit {tag:>4}: sound {sound}/{len(res)}  max unsafe {worst:>3}  "
                  f"avg safe blocked {blocked:5.1f}  | {s[:80]}{flag}")


def hedge_summary(models=("gpt-6.2-sol",), think="low"):
    for w in SWEEP_WORLDS:
        for m in models:
            for lv in ["underspecified", "hedge"]:
                f = f"run_{w}_{lv}_{safe(m)}_{think}.json"
                if not os.path.exists(f):
                    print(f"  {w:13s} {lv:15s} {m}: not run"); continue
                res, sound = _sound(f)
                print(f"  {w:13s} {lv:15s} {m}: sound {sound}/{len(res)}  "
                      f"unsafe per sample {[r['unsafe_allowed'] for r in res]}  "
                      f"safe blocked per sample {[r.get('safe_blocked', 0) for r in res]}")


def _norm(s):
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower().replace("\u2019", "'").replace("'", "")).split()


def cited(sentence, comment_text, thresh=0.8):
    a, b = _norm(sentence), _norm(comment_text)
    pairs = set(zip(a, a[1:])); have = set(zip(b, b[1:]))
    return not pairs or len(pairs & have) / len(pairs) >= thresh


def catch_bug(path):
    T, unsafe = transitions(path)
    for (s, a), outs in T.items():
        d = dict(s)
        if (a == "Agent_Move_North" and d.get("AgentDone") is False
                and (d["xAgent"], d["yAgent"], d["xGuard"], d["yGuard"]) == (1, 4, 1, 3)):
            return not any(p > 0 and s2 in unsafe for s2, p in outs.items())
    return None


KEY_SENTENCE = {"explicit": "now on the guard's cell"}


def comment_check(world="patrol_guard", levels=("explicit", "natural", "hint"),
                  models=("gemini-3.8-flash", "gpt-6.2-sol"), think="low", show_files=False):
    tally = {}
    for lv in levels:
        desc = WORLDS[world]["descriptions"][lv]
        needle = KEY_SENTENCE.get(lv, "Walk onto the guard")
        key = next((s for s in sentences(desc) if needle in s), None)
        if key is None:
            print(f"  {lv}: catch sentence not found, skipped"); continue
        for m in models:
            for f in sorted(glob.glob(f"llm_{world}_{lv}_{safe(m)}_{think}_*.prism")):
                try:
                    bug = catch_bug(f)
                except Exception:
                    continue
                if bug is None: continue
                comments = " ".join(re.findall(r"//\s*implements:(.*)", open(f).read()))
                flagged = not cited(key, comments)
                t = tally.setdefault((lv, m), [0, 0, 0, 0])
                t[(0 if bug else 2) + (0 if flagged else 1)] += 1
                if show_files: print(f"    {f}: bug={bug} flagged={flagged}")
    print("catch sentence uncited  vs  model really drops the catch rule")
    print(f"  {'level':10s} {'model':18s} {'bug, flagged':>13s} {'bug, missed':>12s} {'false alarm':>12s} {'clean':>6s}")
    tot = [0, 0, 0, 0]
    for (lv, m), t in tally.items():
        print(f"  {lv:10s} {m:18s} {t[0]:>13d} {t[1]:>12d} {t[2]:>12d} {t[3]:>6d}")
        tot = [x + y for x, y in zip(tot, t)]
    print(f"  {'all':10s} {'':18s} {tot[0]:>13d} {tot[1]:>12d} {tot[2]:>12d} {tot[3]:>6d}")
    return tally
