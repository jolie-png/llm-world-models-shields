# ===== Evidence of absence vs. no absence report, generated ice worlds (Gemini repairs, sandbox) =====
# Both arms: same start model, same seed, same "explain" feedback, same budget, same quiet window,
# same retry rule. The ONLY difference: the evidence arm also gets the list of outcomes that never
# happened. Resumable: rerun after a disconnect or throttling.
import os, sys, json, time, importlib, collections, __main__ as HG
from google.colab import drive, userdata
from google import genai
from google.genai import types
drive.mount('/content/drive')
gc = genai.Client(api_key=userdata.get('GEMINI_API_KEY'),
                  http_options=types.HttpOptions(timeout=120_000))   # 2-minute limit per call
CFG = types.GenerateContentConfig(temperature=1.0,
        thinking_config=types.ThinkingConfig(thinking_level="low"))
def call_llm(messages):
    contents = [types.Content(role="user" if i % 2 == 0 else "model",
                              parts=[types.Part(text=m)]) for i, m in enumerate(messages)]
    for attempt in range(6):
        try:
            return gc.models.generate_content(model="gemini-3.8-flash",
                                              contents=contents, config=CFG).text
        except Exception as e:
            if attempt == 5: raise
            print("  retrying after:", str(e)[:80]); time.sleep(20 * (attempt + 1))

D = '/content/drive/MyDrive/shield_project_final/'
GEN, OUT = D + 'gen_pilot/', D + 'gen_evidence3/'
os.makedirs(OUT, exist_ok=True)
os.chdir(D)
exec(open("harness.py").read()); exec(open("analysis.py").read())
# repair.py, with one change for BOTH arms: a failed revision does not end the run; the loop keeps
# exploring and asks again at the next trigger, up to the same 8-revision cap.
src = open("repair.py").read()
assert src.count('"counterexample"): break') == 1 and src.count('"absence"): break') == 1
src = src.replace('"counterexample"): break', '"counterexample"):\n            pending = []; continue')
src = src.replace('"absence"): break', '"absence"): continue')
exec(src)
sys.path.insert(0, D); import gen; importlib.reload(gen)

# first 12 generated ice worlds where GPT's model (ice rule removed) is unsound; fixed in advance
WORLDS_EV = ['gen0001_ice', 'gen0003_ice', 'gen0006_ice', 'gen0010_ice', 'gen0015_ice',
             'gen0018_ice', 'gen0020_ice', 'gen0021_ice', 'gen0022_ice', 'gen0026_ice',
             'gen0031_ice', 'gen0032_ice']
RUN = WORLDS_EV
for n in WORLDS_EV:
    gen.register(gen.sample_world(int(n[3:7])), OUT, HG)

def live_count(world):
    T, unsafe = transitions(WORLDS[world]["true_model"])
    return len({s for (s, a) in T if s not in unsafe and dict(s).get("AgentDone") is False})

def grade(world, path):
    T, unsafe = transitions(WORLDS[world]["true_model"]); C, _ = transitions(path)
    live = [k for k in T if k[0] not in unsafe and dict(k[0]).get("AgentDone") is False]
    miss = any(not set(T[k]) <= set(C.get(k, {})) for k in live)
    extra = any(set(C.get(k, {})) - set(T[k]) for k in live)
    return "misses" if miss else ("hedge" if extra else "exact")

os.chdir(OUT)
res_file = OUT + 'evidence3_results.json'
res = json.load(open(res_file)) if os.path.exists(res_file) else {}
for n in RUN:
    start = GEN + f'llm_{n}_omit_ice_gpt_0.prism'          # same start model for both arms
    quiet = 120 * live_count(n)                              # ~30 tries of each move per quiet window
    for style in ["explain", "evidence"]:
        key = f'{n}/{style}'
        if key in res: continue
        hist = repair_loop(call_llm, n, 'omit_ice', start, f'rep3_{n}_{style}', budget=30000,
                           mode='sandbox', seed=0, quiet_steps=quiet, style=style,
                           absence_min=20, verbose=True)
        f = hist[-1]
        res[key] = dict(start_unsafe=hist[0]['unsafe_allowed'], start_grade=grade(n, start),
                        unsafe_after=f['unsafe_allowed'], grade=grade(n, f['model']),
                        rounds=f['rounds'], steps=f['steps'], quiet=quiet,
                        failed_revisions=sum(1 for h in hist if h.get('error')),
                        absence_rounds=sum(1 for h in hist if h.get('kind') == 'absence'))
        json.dump(res, open(res_file, 'w'), indent=1)
        print(key, res[key], flush=True)

for style in ["explain", "evidence"]:
    r = [v for k, v in res.items() if k.endswith('/' + style)]
    g = collections.Counter(x['grade'] for x in r)
    print(f"{style}: n={len(r)}  exact {g['exact']}  hedge {g['hedge']}  misses {g['misses']}  "
          f"sound {sum(x['unsafe_after'] == 0 for x in r)}  "
          f"failed revisions {sum(x['failed_revisions'] for x in r)}")
