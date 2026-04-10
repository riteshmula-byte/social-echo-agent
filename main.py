import json
import os
import importlib
import re
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import parse_qs, urlparse

import requests
import streamlit as st


OLLAMA_API_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2:3b"        # Updated model
OLLAMA_TIMEOUT_SEC = 120            # Reduced: 3b is fast
OLLAMA_RETRIES = 1                  # Reduced retries for speed


# ─── Prompt token budget for 3b context window ───────────────────────────────
MAX_TRANSCRIPT_CHARS = 4000         # 3b handles smaller context well
MAX_HOOKS = 3                       # Fewer hooks to process
MAX_MEMORY = 5                      # Shorter memory window


def extract_video_id(url: str) -> str:
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if "youtu.be" in host:
        return parsed.path.strip("/")
    if "youtube.com" in host:
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [""])[0]
        if parsed.path.startswith("/shorts/"):
            return parsed.path.split("/shorts/", 1)[1].split("/")[0]
    return ""


def _extract_text_from_chunks(chunks: object) -> str:
    parts: list[str] = []
    if isinstance(chunks, list):
        for item in chunks:
            if isinstance(item, dict):
                text = str(item.get("text", "")).strip()
            else:
                text = str(getattr(item, "text", "")).strip()
            if text:
                parts.append(text)
    else:
        for item in chunks:
            text = str(getattr(item, "text", "")).strip()
            if text:
                parts.append(text)
    return " ".join(parts).strip()


def fetch_transcript_via_mcp(url: str) -> str:
    video_id = extract_video_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL. Please provide a valid video link.")

    mcp_error = ""
    yta_error = ""

    try:
        import asyncio
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async def _run_mcp() -> str:
            server = StdioServerParameters(command="youtube-transcript-mcp", args=[])
            async with stdio_client(server) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    attempts = [
                        ("get_transcript", {"url": url, "video_id": video_id}),
                        ("get_transcript", {"url": url}),
                        ("get_youtube_transcript", {"url": url}),
                        ("youtube_transcript", {"url": url}),
                    ]
                    last_tool_error = ""
                    for tool_name, tool_args in attempts:
                        try:
                            result = await session.call_tool(tool_name, tool_args)
                            if hasattr(result, "content") and result.content:
                                return str(result.content)
                            text = str(result)
                            if text and len(text.strip()) > 20:
                                return text
                        except Exception as exc:
                            last_tool_error = str(exc)
                    if last_tool_error:
                        raise RuntimeError(last_tool_error)
                    raise RuntimeError("No MCP transcript content returned.")

        content = asyncio.run(_run_mcp())
        if content and len(content.strip()) > 20:
            return content
    except Exception as exc:
        mcp_error = str(exc)

    try:
        yta_module = importlib.import_module("youtube_transcript_api")
        youtube_transcript_api = getattr(yta_module, "YouTubeTranscriptApi")
        lang_candidates = ["en", "en-IN", "en-US", "en-GB", "hi"]
        fallback_errors: list[str] = []
        text = ""

        if not text and hasattr(youtube_transcript_api, "list_transcripts"):
            try:
                transcripts = youtube_transcript_api.list_transcripts(video_id)
                for lang in lang_candidates:
                    try:
                        chosen = transcripts.find_transcript([lang])
                        text = _extract_text_from_chunks(chosen.fetch())
                        if text:
                            break
                    except Exception:
                        continue
                if not text:
                    for tr in transcripts:
                        try:
                            if getattr(tr, "is_translatable", False):
                                text = _extract_text_from_chunks(tr.translate("en").fetch())
                                if text:
                                    break
                        except Exception:
                            continue
                if not text:
                    for tr in transcripts:
                        try:
                            text = _extract_text_from_chunks(tr.fetch())
                            if text:
                                break
                        except Exception:
                            continue
            except Exception as inner_exc:
                fallback_errors.append(f"list_transcripts failed: {inner_exc}")

        if not text and hasattr(youtube_transcript_api, "get_transcript"):
            try:
                chunks = youtube_transcript_api.get_transcript(video_id, languages=lang_candidates)
                text = _extract_text_from_chunks(chunks)
            except Exception as inner_exc:
                fallback_errors.append(f"get_transcript failed: {inner_exc}")

        if not text:
            try:
                api = youtube_transcript_api()
                if hasattr(api, "fetch"):
                    for lang in lang_candidates:
                        try:
                            fetched = api.fetch(video_id, languages=[lang])
                            text = _extract_text_from_chunks(fetched)
                            if text:
                                break
                        except Exception:
                            continue
                    if not text:
                        fetched = api.fetch(video_id)
                        text = _extract_text_from_chunks(fetched)
                elif hasattr(api, "list"):
                    listed = api.list(video_id)
                    text = _extract_text_from_chunks(listed)
            except Exception as inner_exc:
                fallback_errors.append(f"instance api failed: {inner_exc}")

        if not text:
            raise ValueError(
                "No transcript text returned. " + (" | ".join(fallback_errors) if fallback_errors else "")
            )
        return text
    except Exception as exc:
        yta_error = str(exc)
        raise RuntimeError(
            f"MCP error: {mcp_error or 'n/a'} | Fallback error: {yta_error or 'n/a'}"
        ) from exc


def ollama_chat(
    system_prompt: str,
    user_prompt: str,
    model: str,
    api_url: str,
    timeout_sec: int,
    retries: int,
) -> str:
    headers = {"Content-Type": "application/json"}
    payload = {
        "model": model,
        "stream": False,
        "options": {
            "temperature": 0.6,     # Slightly lower = more predictable JSON
            "num_predict": 512,     # Cap output tokens — 3b generates fast but cap prevents runaway
            "top_p": 0.85,          # Tighter sampling for speed + consistency
            "repeat_penalty": 1.1,
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    last_error = ""
    for attempt in range(retries + 1):
        try:
            response = requests.post(api_url, headers=headers, json=payload, timeout=timeout_sec)
            if response.status_code >= 400:
                raise RuntimeError(f"Ollama API error {response.status_code}: {response.text}")
            data = response.json()
            return data["message"]["content"].strip()
        except requests.exceptions.ReadTimeout:
            last_error = f"Timeout after {timeout_sec}s (attempt {attempt + 1}/{retries + 1})."
        except Exception as exc:
            last_error = str(exc)
    raise RuntimeError(f"{last_error} Try increasing timeout or using a different model.")


def call_llm(
    system_prompt: str,
    user_prompt: str,
    model: str,
    ollama_url: str,
    ollama_timeout_sec: int,
    ollama_retries: int,
) -> str:
    cache_enabled = st.session_state.get("enable_llm_cache", True)
    cache_key = hashlib.sha256(
        f"{model}|{ollama_url}|{system_prompt}|{user_prompt}".encode("utf-8")
    ).hexdigest()
    if cache_enabled:
        llm_cache = st.session_state.get("llm_cache", {})
        if cache_key in llm_cache:
            return llm_cache[cache_key]

    result = ollama_chat(system_prompt, user_prompt, model, ollama_url, ollama_timeout_sec, ollama_retries)

    if cache_enabled:
        llm_cache = st.session_state.get("llm_cache", {})
        llm_cache[cache_key] = result
        if len(llm_cache) > 150:
            st.session_state["llm_cache"] = dict(list(llm_cache.items())[-120:])
        else:
            st.session_state["llm_cache"] = llm_cache
    return result


def heuristic_rank_candidates(candidates: list[list[str]]) -> dict:
    scores: list[float] = []
    for cand in candidates:
        if not cand:
            scores.append(0.0)
            continue
        lens = [len(t) for t in cand if t]
        avg_len = (sum(lens) / len(lens)) if lens else 0
        score = 6.0
        if 70 <= avg_len <= 220:
            score += 1.0
        if any(("?" in t or "!" in t) for t in cand):
            score += 0.5
        if any(("you" in t.lower() or "your" in t.lower()) for t in cand):
            score += 0.5
        scores.append(min(score, 9.0))
    best_index = max(range(len(scores)), key=lambda i: scores[i]) if scores else 0
    return {"best_index": best_index, "scores": scores, "reasoning": "Heuristic fast ranking."}


def heuristic_rank_hooks(hooks: list[str]) -> int:
    """Score each hook and return the index of the best one."""
    if not hooks:
        return 0
    scores: list[float] = []
    for h in hooks:
        score = 0.0
        if len(h) >= 40:
            score += 1.0
        if "?" in h:
            score += 1.5   # questions drive engagement
        if "!" in h:
            score += 0.5
        # Numbers / stats signal specificity
        if re.search(r"\d+", h):
            score += 1.0
        # Power words
        for word in ["secret", "never", "always", "mistake", "truth", "why", "how", "stop", "start"]:
            if word in h.lower():
                score += 0.5
                break
        if any(p in h.lower() for p in ["you ", "your ", "we ", "our "]):
            score += 0.5
        scores.append(score)
    return max(range(len(scores)), key=lambda i: scores[i])


def extract_json_object(text: str) -> dict:
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def clean_lines(text: str) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    out: list[str] = []
    for ln in lines:
        value = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", ln)
        value = re.sub(r"\s+", " ", value).strip().strip("\"'")
        if len(value) >= 12:
            out.append(value)
    return out


# ─── MERGED PLANNER + ANALYST (single LLM call instead of two) ───────────────
def planner_analyst_stage(
    transcript: str,
    memory: list[str],
    model: str,
    ollama_url: str,
    ollama_timeout_sec: int,
    ollama_retries: int,
) -> tuple[dict, list[str]]:
    """
    Combined planner + analyst in ONE LLM call.
    Saves a full round-trip vs. the original two-stage approach.
    """
    memory_text = "\n".join(f"- {m}" for m in memory[-MAX_MEMORY:]) if memory else "- none"
    system = (
        "You are a social media strategist. "
        "Read the transcript carefully and extract real content from it. "
        "Return only a valid JSON object, no explanation, no markdown, no extra text."
    )
    user = (
        "Read the transcript below and return a JSON object with these keys:\n"
        "- tweet_style: one of viral_punchlines, story_thread, educational, controversial\n"
        "- tone: one of casual, professional, aggressive, inspirational\n"
        "- target_audience: short description of who would care about this\n"
        "- number_of_tweets: integer between 1 and 4\n"
        "- quality_threshold: float between 6.5 and 9.0\n"
        "- hooks: a list of exactly 3 strings. Each string must be a punchy, specific angle "
        "taken directly from the transcript content — a surprising fact, a bold claim, "
        "or a provocative question based on what the video actually says. "
        "Do NOT use placeholder text. Write real hooks.\n\n"
        f"Transcript:\n{transcript[:MAX_TRANSCRIPT_CHARS]}\n\n"
        f"Previously used (avoid repeating):\n{memory_text}"
    )
    raw = call_llm(system, user, model, ollama_url, ollama_timeout_sec, ollama_retries)
    parsed = extract_json_object(raw)

    style = str(parsed.get("tweet_style", "viral_punchlines"))
    if style not in {"viral_punchlines", "story_thread", "educational", "controversial"}:
        style = "viral_punchlines"
    tone = str(parsed.get("tone", "casual"))
    if tone not in {"casual", "professional", "aggressive", "inspirational"}:
        tone = "casual"

    strategy = {
        "tweet_style": style,
        "number_of_tweets": max(1, min(4, int(parsed.get("number_of_tweets", 3)))),
        "tone": tone,
        "target_audience": str(parsed.get("target_audience", "general social media")).strip(),
        "short_vs_thread": "short",
        "max_iterations": 1,        # Fixed at 1 for 3b speed
        "risk_mode": "safe",
        "quality_threshold": max(6.5, min(9.0, float(parsed.get("quality_threshold", 7.5)))),
    }

    hooks_raw = parsed.get("hooks", [])
    hooks: list[str] = []
    if isinstance(hooks_raw, list):
        for h in hooks_raw:
            text = str(h).strip()
            # Reject placeholders the model echoes back
            if text and len(text) > 20 and not re.match(r"^hook\d*$", text, re.IGNORECASE):
                hooks.append(text)
        hooks = hooks[:MAX_HOOKS]
    if len(hooks) < 2:
        # Fallback: extract real sentences from raw LLM output
        lines = [ln for ln in clean_lines(raw) if len(ln) > 30 and not re.match(r"^hook\d*$", ln, re.IGNORECASE)]
        hooks = lines[:MAX_HOOKS] if len(lines) >= 2 else []
    if len(hooks) < 2:
        # Last resort: pull sentences directly from transcript
        sentences = re.split(r"(?<=[.!?])\s+", transcript[:3000])
        hooks = [s.strip()[:200] for s in sentences if len(s.strip()) > 40][:MAX_HOOKS]
    if not hooks:
        hooks = [
            "A surprising insight the audience usually misses.",
            "A practical takeaway people can apply today.",
            "The strongest emotional moment to anchor a tweet.",
        ]

    return strategy, hooks


def writer_stage(
    hooks: list[str],
    strategy: dict,
    memory: list[str],
    variation_seed: int,
    model: str,
    ollama_url: str,
    ollama_timeout_sec: int,
    ollama_retries: int,
) -> list[str]:
    num = int(strategy.get("number_of_tweets", 3))
    hooks_text = "\n".join(f"- {h}" for h in hooks[:MAX_HOOKS])
    memory_text = "\n".join(f"- {m}" for m in memory[-MAX_MEMORY:]) if memory else "- none"
    style_instruction = {
        "story_thread": "Connected tweets with callbacks.",
        "viral_punchlines": "Punchy standalone tweets with strong hooks.",
        "educational": "Clear teaching tweets with takeaways.",
        "controversial": "Bold opinionated tweets that spark debate.",
    }.get(str(strategy.get("tweet_style", "viral_punchlines")), "High-performing tweets.")

    system = "You are a tweet writer. Read the hooks and write original tweets based on them. Return only valid JSON, no extra text."
    user = (
        f"Write exactly {num} tweets based on the hooks below.\n"
        f"Style: {strategy.get('tweet_style')}. Tone: {strategy.get('tone')}.\n"
        f"{style_instruction}\n"
        f"Each tweet must be under 280 characters. Use variation style {variation_seed} "
        f"(vary your phrasing and structure from other attempts).\n"
        f"Return a JSON object with a single key 'tweets' containing a list of {num} tweet strings.\n"
        f"Write REAL tweets — do not use placeholder text.\n\n"
        f"Hooks to base tweets on:\n{hooks_text}\n\n"
        f"Do not repeat:\n{memory_text}"
    )
    raw = call_llm(system, user, model, ollama_url, ollama_timeout_sec, ollama_retries)
    parsed = extract_json_object(raw)
    tweets = parsed.get("tweets", []) if isinstance(parsed, dict) else []
    if isinstance(tweets, list) and len(tweets) >= num:
        return [re.sub(r"\s+", " ", str(t)).strip()[:280] for t in tweets[:num]]
    lines = clean_lines(raw)
    fallback = [ln[:280] for ln in lines[:num]]
    while len(fallback) < num:
        fallback.append(hooks[len(fallback) % len(hooks)][:280])
    return fallback[:num]


def critic_ranker_stage(
    candidates: list[list[str]],
    strategy: dict,
    model: str,
    ollama_url: str,
    ollama_timeout_sec: int,
    ollama_retries: int,
) -> dict:
    """Simplified critic for 3b — shorter prompt, faster response."""
    rendered = []
    for idx, cand in enumerate(candidates):
        rendered.append(f"C{idx}: " + " | ".join(cand))

    system = "You are a tweet critic. Return only valid JSON, no extra text."
    user = (
        "Score each candidate 0-10 on virality and clarity.\n"
        f'Return: {{"best_index":0,"scores":[8.0,7.5],"reasoning":"brief"}}\n\n'
        + "\n".join(rendered)
    )
    raw = call_llm(system, user, model, ollama_url, ollama_timeout_sec, ollama_retries)
    parsed = extract_json_object(raw)
    scores_raw = parsed.get("scores", []) if isinstance(parsed, dict) else []
    scores: list[float] = []
    if isinstance(scores_raw, list):
        for score in scores_raw[: len(candidates)]:
            try:
                scores.append(max(0.0, min(10.0, float(score))))
            except Exception:
                scores.append(6.0)
    if not scores:
        scores = [7.0 for _ in candidates]
    best_index = max(range(len(scores)), key=lambda i: scores[i])
    return {
        "best_index": best_index,
        "scores": scores,
        "reasoning": str(parsed.get("reasoning", "")) if isinstance(parsed, dict) else "",
    }


def transcript_stats(text: str) -> dict:
    words = len(re.findall(r"\w+", text))
    return {"words": words, "read_mins": max(1, round(words / 160))}


def upload_tweets_to_x(
    tweets: list[str],
    api_key: str,
    api_secret: str,
    access_token: str,
    access_token_secret: str,
) -> list[dict]:
    tweepy_module = importlib.import_module("tweepy")
    oauth_handler = tweepy_module.OAuth1UserHandler(api_key, api_secret, access_token, access_token_secret)
    client = tweepy_module.API(oauth_handler)
    results: list[dict] = []
    for idx, tweet in enumerate(tweets, start=1):
        try:
            status = client.update_status(status=tweet)
            results.append({"index": idx, "ok": True, "id": getattr(status, "id_str", str(getattr(status, "id", "")))})
        except Exception as exc:
            results.append({"index": idx, "ok": False, "error": str(exc)})
    return results


def render_copy_button(text: str) -> None:
    safe_text = json.dumps(text)
    st.components.v1.html(
        f"""
        <button onclick='navigator.clipboard.writeText({safe_text})'
            style="width:100%;padding:10px;border-radius:8px;border:1px solid #2E75FF;
                   background:#0d1f3d;color:#d6e6ff;font-weight:600;cursor:pointer;">
            Copy to Clipboard
        </button>
        """,
        height=50,
    )


def render_card(title: str, text: str, key_prefix: str) -> None:
    st.markdown(
        f'<div class="result-card"><h4>{title}</h4><p>{text}</p></div>',
        unsafe_allow_html=True,
    )
    render_copy_button(text)


# ─── UI ───────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Social Echo Agent", page_icon="📣", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: radial-gradient(circle at top, #0d1326 0%, #090f1f 45%, #060b16 100%); color: #e8f2ff; }
    .neon-title { text-align:center; font-size:2.3rem; font-weight:800; color:#8fd3ff;
        text-shadow: 0 0 6px rgba(102,195,255,.85), 0 0 12px rgba(52,148,255,.75), 0 0 24px rgba(33,109,255,.65);
        margin-bottom:.3rem; }
    .subtext { text-align:center; color:#a7c5e7; margin-bottom:1.6rem; }
    .result-card { border:1px solid rgba(71,137,255,.7); border-radius:14px; padding:1rem; margin-bottom:.5rem;
        background:linear-gradient(145deg,rgba(15,25,45,.95),rgba(8,14,28,.95));
        box-shadow:0 0 15px rgba(42,125,255,.25); }
    .result-card h4 { color:#8fc9ff; margin-top:0; margin-bottom:.6rem; }
    .result-card p  { color:#d7e8ff; margin:0; line-height:1.5; }
    .kpi-card { border:1px solid rgba(71,137,255,.45); border-radius:12px; padding:.8rem 1rem;
        background:rgba(10,19,36,.85); box-shadow:0 0 10px rgba(42,125,255,.15); margin-bottom:.8rem; }
    .kpi-title { color:#9dc9ff; font-size:.85rem; margin-bottom:.15rem; }
    .kpi-value { color:#e7f1ff; font-size:1.25rem; font-weight:700; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown('<div class="neon-title">Social Echo Agent</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtext">Turn YouTube transcripts into viral hooks and tweets — powered by llama3.2:3b.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Settings")
    ollama_model = st.text_input("Ollama Model", value=os.getenv("OLLAMA_MODEL", OLLAMA_MODEL), placeholder="llama3.2:3b")
    ollama_url   = st.text_input("Ollama URL",   value=os.getenv("OLLAMA_URL", OLLAMA_API_URL))
    ollama_timeout_sec = st.number_input("Timeout (s)", min_value=30, max_value=600,
        value=int(os.getenv("OLLAMA_TIMEOUT_SEC", str(OLLAMA_TIMEOUT_SEC))), step=15)
    ollama_retries = st.number_input("Retries", min_value=0, max_value=3,
        value=int(os.getenv("OLLAMA_RETRIES", str(OLLAMA_RETRIES))), step=1)
    speed_mode = st.selectbox("Speed Mode", ["Turbo", "Fast", "Balanced"], index=0)
    enable_llm_cache = st.toggle("Cache LLM Responses", value=True)
    st.session_state["enable_llm_cache"] = enable_llm_cache
    st.info("llama3.2:3b • merged planner+analyst • parallel writers • heuristic ranking")
    st.divider()
    st.subheader("Auto Upload to X")
    x_api_key            = st.text_input("X API Key",            value=os.getenv("X_API_KEY", ""),            type="password")
    x_api_secret         = st.text_input("X API Secret",         value=os.getenv("X_API_SECRET", ""),         type="password")
    x_access_token       = st.text_input("X Access Token",       value=os.getenv("X_ACCESS_TOKEN", ""),       type="password")
    x_access_token_secret= st.text_input("X Access Token Secret",value=os.getenv("X_ACCESS_TOKEN_SECRET", ""),type="password")

video_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
manual_transcript = st.text_area("Or paste transcript manually", placeholder="Paste transcript text here...", height=120)
run = st.button("Generate Hooks + Tweets", type="primary", use_container_width=True)

# ─── Speed profiles ───────────────────────────────────────────────────────────
SPEED_PROFILES = {
    "Turbo":    {"candidates": 2, "use_llm_critic": False, "chars": MAX_TRANSCRIPT_CHARS},
    "Fast":     {"candidates": 2, "use_llm_critic": False, "chars": MAX_TRANSCRIPT_CHARS},
    "Balanced": {"candidates": 3, "use_llm_critic": True,  "chars": MAX_TRANSCRIPT_CHARS},
}

if run:
    if not video_url.strip():
        st.warning("Please enter a YouTube URL.")
        st.stop()
    if not ollama_model.strip():
        st.warning("Please set an Ollama model in the sidebar.")
        st.stop()

    hooks: list[str] = []
    tweets: list[str] = []
    strategy: dict = {}
    ranking: dict = {}

    try:
        with st.status("Live Agent Log", expanded=True) as status:
            # ── Transcript ──
            transcript_cache = st.session_state.get("transcript_cache", {})
            if manual_transcript.strip():
                st.write("Using manually provided transcript...")
                transcript = manual_transcript.strip()
            elif video_url.strip() in transcript_cache:
                st.write("Using cached transcript...")
                transcript = transcript_cache[video_url.strip()]
            else:
                st.write("Fetching transcript...")
                transcript = fetch_transcript_via_mcp(video_url.strip())
                transcript_cache[video_url.strip()] = transcript
                st.session_state["transcript_cache"] = transcript_cache

            profile = SPEED_PROFILES[speed_mode]
            resolved_model      = ollama_model.strip()
            resolved_ollama_url = ollama_url.strip() or OLLAMA_API_URL
            memory              = st.session_state.get("tweet_memory", [])
            transcript_chunk    = transcript[: profile["chars"]]

            # ── Run cache ──
            signature = hashlib.sha256(
                (transcript_chunk + resolved_model + speed_mode + str(len(memory))).encode()
            ).hexdigest()
            run_cache = st.session_state.get("run_cache", {})

            if signature in run_cache:
                st.write("Using cached generation result...")
                cached  = run_cache[signature]
                hooks   = cached["hooks"]
                tweets  = cached["tweets"]
                strategy= cached["strategy"]
                ranking = cached["ranking"]
                st.session_state["candidates"] = cached.get("candidates", [tweets])
            else:
                # ── Stage 1: Merged planner + analyst (ONE call) ──
                st.write("Planning + extracting hooks (1 call)...")
                strategy, hooks = planner_analyst_stage(
                    transcript_chunk, memory, resolved_model,
                    resolved_ollama_url, int(ollama_timeout_sec), int(ollama_retries),
                )

                # ── Stage 2: Parallel writers ──
                n_candidates = profile["candidates"]
                st.write(f"Generating {n_candidates} tweet candidates in parallel...")
                candidates: list[list[str]] = []
                with ThreadPoolExecutor(max_workers=n_candidates) as executor:
                    future_map = {
                        executor.submit(
                            writer_stage, hooks, strategy, memory, seed,
                            resolved_model, resolved_ollama_url,
                            int(ollama_timeout_sec), int(ollama_retries),
                        ): seed
                        for seed in range(1, n_candidates + 1)
                    }
                    ordered: dict[int, list[str]] = {}
                    for fut in as_completed(future_map):
                        ordered[future_map[fut]] = fut.result()
                    for seed in range(1, n_candidates + 1):
                        candidates.append(ordered[seed])

                # ── Stage 3: Rank (heuristic always for 3b speed; LLM only on Balanced) ──
                if profile["use_llm_critic"]:
                    st.write("LLM ranking candidates...")
                    ranking = critic_ranker_stage(
                        candidates, strategy, resolved_model,
                        resolved_ollama_url, int(ollama_timeout_sec), int(ollama_retries),
                    )
                else:
                    st.write("Heuristic ranking (turbo)...")
                    ranking = heuristic_rank_candidates(candidates)

                best_idx = int(ranking.get("best_index", 0))
                tweets   = candidates[best_idx]

                run_cache[signature] = {"hooks": hooks, "tweets": tweets, "strategy": strategy, "ranking": ranking, "candidates": candidates}
                st.session_state["run_cache"] = run_cache
                st.session_state["candidates"] = candidates

            status.update(label="Pipeline complete ✓", state="complete")

        # ── Persist memory ──
        st.session_state["generated_hooks"]  = hooks
        st.session_state["generated_tweets"] = tweets
        st.session_state["tweet_memory"]     = (memory + hooks[:2] + tweets)[-30:]

        final_score = (
            round(float(ranking["scores"][int(ranking.get("best_index", 0))]), 2)
            if ranking.get("scores") else 0.0
        )
        st.session_state["final_result"] = {
            "final_tweets": tweets,
            "strategy_used": strategy,
            "score": final_score,
        }

        # ── KPIs ──
        stats = transcript_stats(transcript)
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(f'<div class="kpi-card"><div class="kpi-title">Transcript Words</div><div class="kpi-value">{stats["words"]}</div></div>', unsafe_allow_html=True)
        k2.markdown(f'<div class="kpi-card"><div class="kpi-title">Read Time</div><div class="kpi-value">{stats["read_mins"]} min</div></div>', unsafe_allow_html=True)
        k3.markdown(f'<div class="kpi-card"><div class="kpi-title">Best Score</div><div class="kpi-value">{final_score}</div></div>', unsafe_allow_html=True)
        k4.markdown(f'<div class="kpi-card"><div class="kpi-title">Speed Mode</div><div class="kpi-value">{speed_mode}</div></div>', unsafe_allow_html=True)

        with st.expander("Agentic Workflow Report", expanded=False):
            st.write("Merged Planner+Analyst → Parallel Writers → Rank → Output")
            st.json(strategy)
            st.json(ranking)
            st.json(st.session_state["final_result"])

        col1, col2 = st.columns(2)
        best_hook_idx = heuristic_rank_hooks(hooks)
        _candidates = st.session_state.get("candidates", [tweets])
        with col1:
            st.subheader("Hooks")
            for idx, hook in enumerate(hooks, start=1):
                is_best = (idx - 1) == best_hook_idx
                if is_best:
                    st.markdown(
                        '<div style="font-size:0.75rem;color:#4ade80;font-weight:600;'
                        'margin-bottom:4px;letter-spacing:0.05em;">⭐ BEST HOOK</div>',
                        unsafe_allow_html=True,
                    )
                render_card(f"Hook {idx}", hook, f"hook_{idx}")

        # Best tweet = highest scored individual tweet across all candidates
        all_flat = [t for cand in _candidates for t in cand]
        def _tweet_score(t: str) -> float:
            s = 0.0
            if len(t) >= 60: s += 1.0
            if "?" in t or "!" in t: s += 1.0
            if re.search(r"\d+", t): s += 0.5
            if any(w in t.lower() for w in ["you", "your", "we", "our"]): s += 0.5
            return s
        best_tweet_text = max(all_flat, key=_tweet_score) if all_flat else (tweets[0] if tweets else "")

        with col2:
            st.subheader("Final Tweets")
            for idx, tweet in enumerate(tweets, start=1):
                is_best_tweet = tweet == best_tweet_text
                if is_best_tweet:
                    st.markdown(
                        '<div style="font-size:0.75rem;color:#60a5fa;font-weight:600;'
                        'margin-bottom:4px;letter-spacing:0.05em;">⭐ BEST TWEET</div>',
                        unsafe_allow_html=True,
                    )
                render_card(f"Tweet {idx}", tweet, f"tweet_{idx}")

    except Exception as exc:
        st.error(f"Error: {exc}")


# ─── Publish ──────────────────────────────────────────────────────────────────
if st.session_state.get("generated_tweets"):
    st.markdown("---")
    st.subheader("Publish")
    st.caption("Auto-upload your generated tweets directly to X.")
    if st.button("Auto Upload Tweets to X", use_container_width=True):
        if not all([x_api_key.strip(), x_api_secret.strip(), x_access_token.strip(), x_access_token_secret.strip()]):
            st.warning("Please fill all X credentials in the sidebar before uploading.")
        else:
            try:
                with st.status("Uploading to X...", expanded=True) as up_status:
                    results = upload_tweets_to_x(
                        st.session_state["generated_tweets"],
                        x_api_key.strip(), x_api_secret.strip(),
                        x_access_token.strip(), x_access_token_secret.strip(),
                    )
                    for item in results:
                        if item["ok"]:
                            st.write(f"Tweet {item['index']} uploaded (id: {item['id']}).")
                        else:
                            st.write(f"Tweet {item['index']} failed: {item['error']}")
                    if all(item["ok"] for item in results):
                        up_status.update(label="All tweets uploaded", state="complete")
                    else:
                        up_status.update(label="Upload finished with some failures", state="error")
            except Exception as exc:
                st.error(f"Upload failed. Details: {exc}")