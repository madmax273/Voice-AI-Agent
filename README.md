# Voice AI Agent

A learning-by-doing project: a voice assistant built from scratch in Python, one
phase at a time. You speak to it, it thinks, and it speaks back — and it
remembers the conversation. It listens continuously, you can interrupt it
mid-sentence, and it hangs up when you say goodbye.

Built to be **as free as possible**: the only account required is a free
[Groq](https://console.groq.com) API key (no credit card). Everything else is
free and mostly local.

---

## What it does today

A spoken, agentic conversation loop that decides its own actions:

```
                        knowledge/ (your docs) → indexed at startup
                                    │
🎤 listen  →  🧠 brain ⇄ 🛠 tools  →  🔊 speak
   (mic → Whisper)   (LLM decides)    (text → voice, interruptible)
        ↑____________ memory ____________↓

   tools: search_documents (RAG), get_current_time, web_search (Tavily),
          hang_up (ends the call)
```

1. **Listen** — a background thread watches the microphone, cuts out each thing
   you say when you go quiet, and transcribes it (Groq Whisper).
2. **Brain (agent)** — the LLM answers directly, or chooses a tool (search your
   documents, get the time, search the web, hang up), sees the result, then answers.
3. **Speak** — turns the reply into speech and plays it. If you start talking
   while it speaks, playback stops and your new question is answered.
4. **Memory** — remembers earlier turns in the session, so follow-ups work.

The model decides *when* to use each tool — none is forced on every question.
A greeting ("Hi, I am Sentry…") starts the call, and saying goodbye makes the
model call `hang_up`, which ends the session after the farewell.

## The free stack

| Stage  | Tool | Runs where | Key needed? |
|--------|------|-----------|-------------|
| Speech-to-text | Groq `whisper-large-v3` | Cloud | Yes (free Groq key) |
| Brain (LLM)    | Groq `openai/gpt-oss-20b` | Cloud | Yes (same key) |
| Text-to-speech | `edge-tts` (Microsoft neural voices) | Cloud | No |
| Mic capture + playback | `sounddevice` + `soundfile` | Local | No |
| Embeddings (RAG) | `fastembed` (BAAI/bge-small-en) | Local | No |
| Document parsing | `pypdf` (PDFs), plain read (txt/md) | Local | No |
| Web search (optional) | Tavily API | Cloud | Yes (free Tavily key) |

## Project layout

| File | Responsibility |
|------|----------------|
| `main.py` | The call: greeting, listen loop, barge-in, hang-up; wires the pieces together |
| `src/listen.py` | The `Listener` (mic thread, turn detection), `find_mic`, transcription |
| `src/vad.py` | Silero VAD: a small neural network that says whether each 32 ms of audio is speech (ONNX model in `models/`) |
| `src/speak.py` | Text → speech (edge-tts) and interruptible playback |
| `src/brain.py` | Talk to the LLM; run the tool-calling loop until it answers |
| `src/tools.py` | Tools the LLM can call: documents, time, web search, hang up |
| `src/knowledge.py` | Load + chunk + embed your documents; retrieve relevant snippets |
| `src/log_setup.py` | Log files per session and the `LOG_MODE` terminal switch |
| `knowledge/` | Drop your `.txt`, `.md`, `.pdf` files here for the agent to answer over |
| `logs/` | Session logs (`latest.log` = current run); git-ignored |
| `tests/` | Fast unit tests (network, mic and speakers are mocked) |
| `.env` | Your secrets and settings (git-ignored, never committed) |
| `.env.example` | Template listing every setting, with placeholder values only |

Each `src/` module hides its provider behind one small function, so any stage
can be swapped (e.g. a different LLM or a local Whisper) without touching the
others.

## Setup

1. Create the environment and install dependencies:
   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
2. Get a free key at https://console.groq.com/keys (and optionally a Tavily key
   at https://tavily.com for web search).
3. Copy `.env.example` to `.env` and fill in your keys:
   ```
   GROQ_API_KEY=gsk_your_key_here
   TAVILY_API_KEY=tvly_your_key_here   # optional, for web_search
   ```

### Settings (in `.env`)

| Setting | Values | What it does |
|---------|--------|--------------|
| `MIC_DEVICE` | blank, a number, or part of a name (e.g. `OnePlus`) | Which microphone to record from. Blank = Windows default (often the laptop mic). |
| `SPEAKER_DEVICE` | blank, a number, or part of a name | Which speaker/headphones replies play through. Blank = Windows default. |
| `IDLE_TIMEOUT_SECONDS` | number (default `60`) | If nobody speaks for this long, the agent says goodbye and hangs up. |
| `ECHO_CANCEL` | `on` / `off` (default `on`) | Removes the agent's own voice from the mic so it can hear you over speakers. A learning version: headphones still work best. |
| `BARGE_IN` | `on` / `off` | `on`: you can talk over the agent and it stops. `off`: it finishes each reply first. |
| `VAD` | `silero` / `rms` (default `silero`) | How speech is detected. `silero` uses a neural network (ignores steady noise, copes with quiet mics). `rms` uses the old loudness threshold, for comparison. |
| `LOG_MODE` | `debug` / `dev` / `serving` | `debug`: everything shows in the terminal. `dev` / `serving`: terminal shows only warnings and errors. The log file always records. |

## Run it

```powershell
.venv\Scripts\python.exe main.py
```

No Enter key needed: the agent greets you and listens. Talk normally; to
interrupt it, just start speaking. Say **"goodbye"** to hang up (or press Ctrl+C).

Helpful commands:
```powershell
.venv\Scripts\python.exe main.py --list-mics    # show microphones and their numbers
.venv\Scripts\python.exe main.py --check-mic    # measure how loud your voice is (8 s)
```

Session logs are written to `logs/`. Open `logs\latest.log` to see the current run,
or the `session_<date>_<time>.log` files for past runs.

**Tips:** use headphones so the agent doesn't hear its own voice through the
speakers. Bluetooth earbuds must be connected with their microphone active, or
set `MIC_DEVICE` to a microphone that works.

## Run the tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

---

## Progress log

- **Phase 1 — Text in, voice out.** Typed a question, LLM answered, spoken aloud.
- **Phase 1.5 — Conversation memory.** Keeps a list of the exchange and re-sends
  it each turn, so the assistant remembers context within a session.
- **Phase 2 — Microphone.** Speak instead of type; audio is recorded and
  transcribed with Groq Whisper.
- **Phase 3 — Documents (RAG).** Drop files in `knowledge/`; the agent retrieves
  the relevant snippets and answers grounded in them, saying "I don't know" when
  the answer isn't there.
- **Phase 4 — Tools / function-calling.** The LLM now *decides* when to act: it
  calls `search_documents` for doc questions, `get_current_time` for the clock,
  or answers directly — a real agent, not a fixed pipeline. ✅
- **Phase 5 — Live call.** Continuous listening (voice-activity detection),
  barge-in (interrupting the agent), a spoken greeting, a `hang_up` tool, a
  `web_search` tool (Tavily), selectable microphone, and per-session logs with a
  `LOG_MODE` switch. ✅ *(current state)*

### Real-world fixes we hit along the way (worth remembering)
- Old `groq` library was incompatible with newer `httpx` → upgraded `groq`.
- A model name was retired → query `client.models.list()` for what's available;
  the model name lives in one easy-to-change spot in `src/brain.py`.
- Windows console couldn't print some characters → forced UTF-8 output.
- Old `edge-tts` got 403s from Microsoft → upgraded it.
- `playsound` locked the audio file (worsened by OneDrive sync) → each reply now
  writes to a unique temp file outside the project folder.

---

## Roadmap (what's next)

Learning goal: evolve this toward a production-ready agent, one phase at a time.

- **Phase 5 (finish).** ✅ Speaker output device (`SPEAKER_DEVICE`) and a short
  echo guard after each reply are in. Still to do: tune the mic thresholds on
  your own speech with `--check-mic`. Echo is reduced, not eliminated, so
  headphones are still recommended.
- **Phase 6 — Evals.** Measure quality systematically (tool-choice accuracy,
  retrieval accuracy, hang-up detection, latency) so improvements are provable.
- **Phase 7 — Production hardening.** Persistent memory across restarts, history
  trimming, saving only the words actually spoken when interrupted, streaming
  replies to cut latency, caching embeddings, and mic reconnect on error.

## Design docs

- Spec: `docs/superpowers/specs/2026-09-22-voice-ai-agent-design.md`
- Phase 1 plan: `docs/superpowers/plans/2026-09-22-phase1-text-to-voice.md`
