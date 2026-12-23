"""One function to call any model: Google (Gemini, Gemma), OpenAI (GPT) or Anthropic (Claude).

    text, info = llm_generate(client, model, prompt, thinking="low", temperature=1.0)

`client` is whichever SDK client matches the model:
    from google import genai;  genai.Client(api_key=...)
    from openai import OpenAI; OpenAI(api_key=...)
    import anthropic;          anthropic.Anthropic(api_key=...)
    OpenRouter (open-weight models such as DeepSeek, Qwen, GLM, Kimi; names like 'company/model'):
                               OpenAI(api_key=..., base_url="https://openrouter.ai/api/v1")
`thinking`: None = the model's default; "low" / "medium" / "high" = reasoning effort
    (Gemini thinking_level, OpenAI reasoning_effort, Claude adaptive thinking + effort).
`temperature` is sent to Google models only: current OpenAI reasoning models and Claude models
    use their default sampling (temperature 1.0), so all providers sample at the same setting.
`info` holds token counts and the exact model version, for the run log.
"""

def safe(model):
    """Model name usable in a file name: 'deepseek/deepseek-v4' -> 'deepseek__deepseek-v4'."""
    return model.replace("/", "__").replace(":", "-")

def provider_of(model):
    m = model.lower()
    if "/" in m: return "openrouter"     # OpenRouter names look like 'company/model'

    if m.startswith(("gemini", "gemma")): return "google"
    if m.startswith(("gpt", "o1", "o3", "o4", "o5", "chatgpt")): return "openai"
    if m.startswith("claude"): return "anthropic"
    raise ValueError(f"don't know which company makes {model!r}")

def llm_generate(client, model, prompt, thinking=None, temperature=1.0, stream=None):
    p = provider_of(model)

    if p == "google":
        config = {"temperature": temperature}
        if thinking: config["thinking_config"] = {"thinking_level": thinking}
        if stream is None: stream = model.startswith("gemma")
        if stream:   # long answers arrive piece by piece, avoiding server time-outs
            text, u, version = "", None, None
            for chunk in client.models.generate_content_stream(model=model, contents=prompt, config=config):
                text += getattr(chunk, "text", None) or ""
                u = getattr(chunk, "usage_metadata", None) or u
                version = getattr(chunk, "model_version", None) or version
        else:
            r = client.models.generate_content(model=model, contents=prompt, config=config)
            text, u, version = r.text or "", getattr(r, "usage_metadata", None), getattr(r, "model_version", None)
        return text, dict(model_version=version,
                          prompt_tokens=getattr(u, "prompt_token_count", None),
                          output_tokens=getattr(u, "candidates_token_count", None),
                          thinking_tokens=getattr(u, "thoughts_token_count", None),
                          total_tokens=getattr(u, "total_token_count", None))

    if p in ("openai", "openrouter"):   # OpenRouter speaks the OpenAI API
        kw = dict(model=model, messages=[{"role": "user", "content": prompt}])
        # reasoning models only accept the default temperature, so we leave it unset (default = 1.0)
        if thinking: kw["reasoning_effort"] = thinking
        r = client.chat.completions.create(**kw)
        u = getattr(r, "usage", None)
        details = getattr(u, "completion_tokens_details", None)
        return r.choices[0].message.content or "", dict(
            model_version=getattr(r, "model", None),
            prompt_tokens=getattr(u, "prompt_tokens", None),
            output_tokens=getattr(u, "completion_tokens", None),
            thinking_tokens=getattr(details, "reasoning_tokens", None),
            total_tokens=getattr(u, "total_tokens", None))

    if p == "anthropic":
        # Current Claude models take no temperature (sampling uses the default), and set thinking as
        # "adaptive" plus an effort level (low / medium / high). None = the model's own default.
        kw = dict(model=model, messages=[{"role": "user", "content": prompt}], max_tokens=32000)
        if thinking:
            kw["thinking"] = {"type": "adaptive"}
            kw["output_config"] = {"effort": thinking}
        # streaming avoids time-outs on long answers
        with client.messages.stream(**kw) as s:
            r = s.get_final_message()
        text = "".join(b.text for b in r.content if getattr(b, "type", None) == "text")
        u = r.usage
        return text, dict(model_version=getattr(r, "model", None),
                          prompt_tokens=getattr(u, "input_tokens", None),
                          output_tokens=getattr(u, "output_tokens", None),
                          thinking_tokens=None,
                          total_tokens=(u.input_tokens or 0) + (u.output_tokens or 0))

def error_code(e):
    """HTTP-ish status of an SDK exception, or 'timeout' / 'overloaded'; used to decide whether to retry."""
    msg = str(e).lower()
    if "timed out" in msg or "timeout" in type(e).__name__.lower(): return "timeout"
    if "overloaded" in msg: return 529
    for attr in ("code", "status_code", "status"):
        v = getattr(e, attr, None)
        if isinstance(v, int): return v
    return getattr(e, "code", None)

RETRY_CODES = (408, 429, 500, 502, 503, 504, 529, "timeout")
