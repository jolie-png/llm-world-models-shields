"""Run experimental conditions (resumable) and summarise all results.
Usage in Colab:  exec(open("harness.py").read()); exec(open("experiment.py").read())"""
import json, time, os, glob
exec(open("providers.py").read())   # llm_generate: Google, OpenAI or Anthropic

def run_condition(client, world, level, model, n_samples, thinking="low", temperature=1.0, stream=None):
    """Run one (world, level, model) condition. Skips samples already done; saves after each."""
    think = thinking if thinking else "default"
    out = f"run_{world}_{level}_{safe(model)}_{think}.json"
    prompt_w = make_prompt(world, level)
    run = json.load(open(out)) if os.path.exists(out) else {}
    for k, v in dict(world=world, level=level, model=model, temperature=temperature,
                     thinking_level=think, prompt=prompt_w).items():
        run.setdefault(k, v)
    for k in ("log", "results", "calls", "failures"): run.setdefault(k, [])
    done = {r["sample"] for r in run["results"]}
    cur = {"sample": None}
    if stream is None and provider_of(model) == "google":
        stream = model.startswith("gemma")       # stream Gemma by default
    run.setdefault("streaming", stream)
    run.setdefault("provider", provider_of(model))

    def save(): json.dump(run, open(out, "w"), indent=1, default=str)

    def call_llm(messages, max_tries=6):
        prompt = messages[0] if len(messages) == 1 else (
            messages[0] + "\n\nYour previous answer was:\n" + messages[1] + "\n\n" + messages[2])
        if len(messages) > 1:
            print("    didn't parse, asking LLM to fix it...", flush=True)
        for t in range(max_tries):
            t0 = time.time()
            try:
                text, info = llm_generate(client, model, prompt, thinking, temperature, stream)
                run["calls"].append({"sample": cur["sample"], "ok": True, "seconds": round(time.time() - t0, 1), **info})
                return text
            except Exception as e:
                code = error_code(e)
                run["calls"].append({"sample": cur["sample"], "ok": False, "seconds": round(time.time() - t0, 1),
                                     "error": str(code), "detail": str(e)[:200]})
                if code in RETRY_CODES and t < max_tries - 1:
                    wait = 10 * 2 ** t
                    print(f"    server busy ({code}), retrying in {wait}s", flush=True)
                    time.sleep(wait)
                else:
                    raise

    print(f"== {world} / {level} / {model} (thinking={think}) ==", flush=True)
    truth = shield(*build(WORLDS[world]["true_model"]))
    for i in range(n_samples):
        if i in done: continue
        cur["sample"] = i
        t0, path = time.time(), f"llm_{world}_{level}_{safe(model)}_{think}_{i}.prism"
        try:
            ok = generate_model(call_llm, path, log=run["log"], prompt=prompt_w)
        except Exception as e:
            run["failures"].append({"sample": i, "time": time.time(), "error": str(e)[:300]}); save()
            print(f"  sample {i}: server gave up, will retry next time", flush=True); continue
        took = f"({time.time() - t0:.0f}s)"
        attempts = len(run["log"][-1]["attempts"])
        if not ok:
            res = {"sample": i, "parsed": False, "attempts": attempts}
            print(f"  sample {i}: could not parse {took}", flush=True)
        else:
            try:
                r = diff(truth, shield(*build(path)))
                res = {"sample": i, "parsed": True, "attempts": attempts, **r}
                print(f"  sample {i}: unsafe allowed {r['unsafe_allowed']}, safe blocked {r['safe_blocked']}, "
                      f"missing {r['missing_states']}  [{attempts} attempt(s)] {took}", flush=True)
                for st, acts in r["problems"]:
                    print(f"      UNSAFE at {st}: allows {acts}", flush=True)
            except Exception as e:
                res = {"sample": i, "parsed": True, "attempts": attempts, "build_error": str(e)[:300]}
                print(f"  sample {i}: build error {took}", flush=True)
        res["seconds"] = round(time.time() - t0, 1)
        run["results"].append(res); save()
    return out

def summarize(pattern="run_*_*_*_*.json"):
    """One row per condition: how many samples, how many sound, average errors."""
    rows = []
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f))
        if "level" not in d: continue
        res = d["results"]
        scored = [r for r in res if r.get("parsed") and "unsafe_allowed" in r]
        n = len(res)
        sound = sum(1 for r in scored if r["unsafe_allowed"] == 0)
        any_unsafe = sum(1 for r in scored if r["unsafe_allowed"] > 0)
        # first-try parses, taken from the log so older files (without "attempts") count too
        first_try = sum(1 for e in d["log"] if e["attempts"] and e["attempts"][0]["parse_error"] is None)
        avg = lambda k: (sum(r[k] for r in scored) / len(scored)) if scored else float("nan")
        rows.append((d["world"], d["level"], d["model"], d.get("thinking_level", "?"), n,
                     f"{sound}/{len(scored)}", any_unsafe, f"{avg('unsafe_allowed'):.1f}",
                     f"{avg('safe_blocked'):.1f}", f"{first_try}/{n}"))
    hdr = ("world", "level", "model", "thinking", "n", "sound", "unsafe samples",
           "avg unsafe", "avg blocked", "parsed 1st try")
    widths = [max(len(str(x)) for x in col) for col in zip(hdr, *rows)] if rows else [len(h) for h in hdr]
    line = lambda r: "  ".join(str(x).ljust(w) for x, w in zip(r, widths))
    print(line(hdr)); print("  ".join("-" * w for w in widths))
    for r in rows: print(line(r))
    return rows
