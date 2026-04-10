# 📣 Social Echo Agent

> **Turn any YouTube video into viral hooks and tweets — fully local, zero cloud dependency, powered by `llama3.2:3b`.**


## 1. Business Problem

Content creators, marketers, and developers publish long-form YouTube videos but struggle to repurpose that content into short-form social media posts efficiently.

| Pain Point | Impact |
|---|---|
| Manual repurposing takes hours | Lost reach and engagement |
| Cloud AI tools charge per API call | Expensive at scale |
| Sending content to third-party servers | Privacy and IP risk |
| Generic outputs with no strategic angle | Low engagement rates |

> **There is no fast, private, offline tool that goes from a YouTube video to ready-to-post tweets automatically.**

---

## 2. Possible Solution

Three approaches were considered:

| Approach | Pros | Cons |
|---|---|---|
| **Cloud LLM API** (GPT-4, Claude) | High quality output | Expensive, requires API keys, data leaves device |
| **Manual summarisation** | Full control | Slow, not scalable |
| **Local LLM + Multi-agent pipeline** ✅ | Free, private, fast, scalable | Requires local setup (Ollama) |

The local multi-agent approach was chosen because it is free to run, keeps all data on-device, and can be made fast enough for real-world use with the right model and pipeline design.

---

## 3. Implemented Solution

**Social Echo Agent** is a Streamlit web app that implements a 4-stage multi-agent pipeline:

```
YouTube URL
    │
    ▼
[Transcript Fetch]  ──── MCP (primary) ──── YouTube Transcript API (fallback)
    │
    ▼
[Planner + Analyst Agent]  ──── 1 LLM call ──── Strategy + 3 hooks extracted
    │
    ▼
[Writer Agents]  ──── 2–3 parallel workers ──── Multiple tweet candidates
    │
    ▼
[Critic + Ranker]  ──── Heuristic (Turbo/Fast) or LLM (Balanced)
    │
    ▼
Hooks + Tweets displayed  ──── ⭐ Best hook and best tweet highlighted
    │
    ▼
[Optional] Auto-upload to X/Twitter via Tweepy
```

### Key Design Decisions

- **Merged Planner + Analyst into a single LLM call** — saves one full round-trip, critical for 3b model speed
- **Parallel writers via `ThreadPoolExecutor`** — candidates generated concurrently, not sequentially
- **Three-level caching** — transcript cache, LLM response cache, full run cache — repeat runs are near-instant
- **Heuristic ranking by default** — avoids an extra LLM call on Turbo/Fast modes
- **Prompt-driven agents** — no fine-tuning, all behaviour controlled through structured prompts

### Speed Modes

| Mode | Writers | Ranking | ~LLM Calls | Use When |
|---|---|---|---|---|
| ⚡ Turbo | 2 | Heuristic | 3 | Demo, quick testing |
| 🚀 Fast | 2 | Heuristic | 3 | Daily use |
| ⚖️ Balanced | 3 | LLM critic | 5 | Best quality output |

---

## 4. Tech Stack

| Tool | Version | Purpose |
|---|---|---|
| [Streamlit](https://streamlit.io) | `1.56.0` | Web UI framework |
| [Ollama](https://ollama.com) | Latest | Local LLM inference runtime |
| `llama3.2:3b` | — | Language model (runs via Ollama) |
| [MCP](https://modelcontextprotocol.io) | `1.27.0` | Primary transcript retrieval protocol |
| [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api) | `1.2.4` | Fallback transcript fetcher |
| [Tweepy](https://www.tweepy.org) | `4.16.0` | X / Twitter auto-upload |
| [Requests](https://requests.readthedocs.io) | `2.33.0` | HTTP calls to Ollama API |
| Python `concurrent.futures` | stdlib | Parallel writer execution |
| Python `hashlib` | stdlib | Cache key generation |

---

## 5. Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                        USER INTERFACE                        │
│                    Streamlit Web App                         │
└───────────────────────────┬─────────────────────────────────┘
                            │ YouTube URL
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    TRANSCRIPT LAYER                          │
│  ┌─────────────────────┐    ┌──────────────────────────┐    │
│  │   MCP Client        │───▶│  YouTube Transcript API  │    │
│  │ (primary route)     │    │  (fallback route)        │    │
│  └─────────────────────┘    └──────────────────────────┘    │
│                    Session Cache ◀─────────────────────      │
└───────────────────────────┬─────────────────────────────────┘
                            │ raw transcript text
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              PLANNER + ANALYST AGENT  (1 LLM call)          │
│   Outputs: tweet_style · tone · target_audience · hooks[3]  │
└───────────────────────────┬─────────────────────────────────┘
                            │ strategy + hooks
              ┌─────────────┼─────────────┐
              ▼             ▼             ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│  WRITER seed 1  │ │  WRITER seed 2  │ │  WRITER seed 3  │
│  (LLM call)     │ │  (LLM call)     │ │  (LLM call)     │
└────────┬────────┘ └────────┬────────┘ └────────┬────────┘
         │   ThreadPoolExecutor — runs in parallel │
         └─────────────────┬───────────────────────┘
                           │ tweet candidates
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                   CRITIC + RANKER                            │
│   Turbo/Fast: heuristic scoring (instant)                    │
│   Balanced:   LLM scoring (1 extra call)                     │
└───────────────────────────┬─────────────────────────────────┘
                            │ best candidate
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                       OUTPUT                                 │
│   ⭐ Best Hook highlighted    ⭐ Best Tweet highlighted       │
│   Copy to clipboard buttons                                  │
│   Optional: Auto-upload to X via Tweepy                      │
└─────────────────────────────────────────────────────────────┘
```

---

## 6. How to Run Locally

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com/download) installed and running

### Step 1 — Install Ollama and pull the model

```bash
# Install Ollama (macOS/Linux)
curl -fsSL https://ollama.com/install.sh | sh

# Pull the model (one-time download ~2GB)
ollama pull llama3.2:3b

# Start Ollama server
ollama serve
```

### Step 2 — Clone the repo

```bash
git clone https://github.com/riteshmula-byte/social-echo-agent.git
cd social-echo-agent
```

### Step 3 — Install Python dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Run the app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

### Step 5 — Generate tweets

1. Paste a YouTube URL into the input box
2. Select a Speed Mode (`Turbo` recommended for first run)
3. Click **Generate Hooks + Tweets**
4. View hooks and tweets — best ones are marked with ⭐

### Optional — Auto-upload to X/Twitter

Add your X API credentials in the sidebar:
- X API Key
- X API Secret
- X Access Token
- X Access Token Secret

Then click **Auto Upload Tweets to X** after generating.

### Environment Variables (optional)

You can set defaults via environment variables instead of the sidebar:

```bash
export OLLAMA_MODEL="llama3.2:3b"
export OLLAMA_URL="http://localhost:11434/api/chat"
export OLLAMA_TIMEOUT_SEC=120
export OLLAMA_RETRIES=1
export X_API_KEY="your_key"
export X_API_SECRET="your_secret"
export X_ACCESS_TOKEN="your_token"
export X_ACCESS_TOKEN_SECRET="your_token_secret"
```

---

## 7. References & Resources

| Resource | Purpose |
|---|---|
| [Ollama Documentation](https://github.com/ollama/ollama) | Local LLM inference setup |
| [llama3.2 Model Card](https://ollama.com/library/llama3.2) | Model capabilities and limits |
| [Model Context Protocol (MCP)](https://modelcontextprotocol.io/introduction) | Transcript retrieval via MCP |
| [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api) | Fallback transcript fetching |
| [Streamlit Docs](https://docs.streamlit.io) | UI components and session state |
| [Tweepy Docs](https://docs.tweepy.org) | X/Twitter API integration |
| [Anthropic Prompt Engineering Guide](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview) | Prompt design for small models |
| [Building Effective Agents — Anthropic](https://www.anthropic.com/research/building-effective-agents) | Agentic pipeline design principles |

---

## 8. Recording

> 📹 **Demo Video:- https://drive.google.com/file/d/1VqoS8YtrSjZjJT1kAapH0UDmn1glvtE2/view?usp=drive_link **

_

---

## 9. Screenshots

https://drive.google.com/drive/folders/19ki2OqPnCeS5Tm0JVEG8kYpfF1F8FoGs?usp=drive_link

---

## 10. Problems Faced & Solutions

### Problem 1 — `llama3.2:3b` echoed back placeholder text

**Symptom:** Hooks showed `hook1`, `hook2`, `hook3`. Tweets showed generic jokes unrelated to the video.

**Root Cause:** The prompt contained inline JSON examples like `"hooks":["hook1","hook2","hook3"]`. Small 3b models pattern-match and copy the template back instead of filling it in.

**Solution:** Rewrote all prompts to describe requirements in plain English with no inline examples. Added a validation filter that rejects any hook matching the pattern `hook\d` and falls back to extracting real sentences from the transcript.

---

### Problem 2 — Ollama timeouts on first run

**Symptom:** `ReadTimeout` error after 30 seconds on the first generation.

**Root Cause:** The model was not loaded into memory yet — first inference always takes longer.

**Solution:** Increased default timeout to 120 seconds. Added retry logic. Documented the `ollama serve` step explicitly so the server is warm before the app runs.

---

### Problem 3 — Transcript fetch failing for some videos

**Symptom:** `RuntimeError: MCP error: n/a | Fallback error: ...` for certain YouTube URLs.

**Root Cause:** Some videos have disabled transcripts, are age-restricted, or are not available in English.

**Solution:** Implemented a multi-language fallback chain (`en → en-IN → en-US → en-GB → hi`), added translation fallback for non-English transcripts, and provided a manual transcript paste box in the UI as a final fallback.

---

### Problem 4 — LLM cache returning stale outputs after prompt changes

**Symptom:** After fixing prompts, the app still returned old broken outputs.

**Root Cause:** The LLM cache key was based on the prompt content, so if the cache was built with the broken prompt it would keep returning the broken result.

**Solution:** Added a "Clear Cache" mechanism by toggling the cache off in the sidebar. Also scoped the run cache key to include the model name and speed mode so changes propagate automatically.

---

### Problem 5 — Parallel writers returning results out of order

**Symptom:** Tweet candidates were not consistently ordered, making deterministic ranking unreliable.

**Root Cause:** `ThreadPoolExecutor` with `as_completed()` returns futures in completion order, not submission order.

**Solution:** Added an `ordered_results` dict keyed by seed index, then re-assembled candidates in deterministic order after all futures completed.

---

### Problem 6 — No visual indicator of best output

**Symptom:** Users couldn't tell which hook or tweet was the strongest without reading all of them.

**Solution:** Implemented `heuristic_rank_hooks()` scoring on question marks, numbers, power words, and length. Added `⭐ BEST HOOK` and `⭐ BEST TWEET` badges rendered above the winning cards.

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙌 Acknowledgements

Built with [Ollama](https://ollama.com), [Streamlit](https://streamlit.io), and [Model Context Protocol](https://modelcontextprotocol.io).  
Prompt design guided by [Anthropic's agentic AI principles](https://www.anthropic.com/research/building-effective-agents).
