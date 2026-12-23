# ===== Regrade the final models with the game-reading shield (Proposition 1). No API calls. =====
# Run AFTER the evidence cell, in the same notebook (it reuses WORLDS_EV, transitions, grade, ...).
import os, glob, json, collections
D = '/content/drive/MyDrive/shield_project_final/'
os.chdir(D)
exec(open("extras2.py").read()); exec(open("extras3.py").read())
OUT = D + 'gen_evidence3/'
os.chdir(OUT)
res = json.load(open('evidence3_results.json'))

def final_model(n, style):
    """The accepted model the run ended with: the latest revision whose grade and Pmax-shield
    unsafe count match what the run recorded (failed revisions are written but not accepted)."""
    r = res[f'{n}/{style}']
    truth = shield(*build(WORLDS[n]["true_model"]))
    files = sorted(glob.glob(f'rep3_{n}_{style}_r*.prism'),
                   key=lambda f: int(f.rsplit('_r', 1)[1].split('.')[0]), reverse=True)
    for f in files:
        try:
            if grade(n, f) == r['grade'] and diff(truth, shield(*build(f)))['unsafe_allowed'] == r['unsafe_after']:
                return f
        except Exception:
            pass
    return GEN + f'llm_{n}_omit_ice_gpt_0.prism'       # no accepted revision: the start model

rows = {}
for key in sorted(res):
    n, style = key.split('/')
    f = final_model(n, style)
    truth = shield(*build(WORLDS[n]["true_model"]))
    _, unsafe_true = transitions(WORLDS[n]["true_model"])
    _, unsafe_model = keyed_choices(f)
    marks = unsafe_true <= unsafe_model                 # condition (i): every unsafe state marked
    cov = covers(f, n)                                  # condition (ii): every real outcome allowed
    g = diff(truth, qual_game_shield(f))
    p = diff(truth, shield(*build(f)))
    rows[key] = dict(grade=res[key]['grade'], covers=cov, marks_unsafe=marks,
                     game_unsafe=g['unsafe_allowed'], game_blocked=g['safe_blocked'],
                     pmax_unsafe=p['unsafe_allowed'], pmax_blocked=p['safe_blocked'])
    print(key, rows[key], flush=True)
json.dump(rows, open('evidence3_game.json', 'w'), indent=1)

for style in ["explain", "evidence"]:
    r = [v for k, v in rows.items() if k.endswith('/' + style)]
    print(style, 'n =', len(r),
          '| meet Prop.1', sum(x['covers'] and x['marks_unsafe'] for x in r),
          '| game sound', sum(x['game_unsafe'] == 0 for x in r),
          '| game safe-blocked (total)', sum(x['game_blocked'] for x in r),
          '| Pmax sound', sum(x['pmax_unsafe'] == 0 for x in r),
          '| Pmax safe-blocked (total)', sum(x['pmax_blocked'] for x in r))
