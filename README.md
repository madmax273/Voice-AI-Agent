# Voice AI Agent

A learning-by-doing project: a voice assistant built from scratch in Python, one
phase at a time. You speak to it, it thinks, and it speaks back — and it
remembers the conversation.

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
   (mic → Whisper)   (LLM decides)    (text → voice)
        ↑____________ memory ____________↓

   tools: search_documents (RAG), get_current_time
```

1. **Listen** — records your microphone, transcribes it to text (Groq Whisper).
2. **Brain (agent)** — the LLM answers directly, or chooses to call a tool
   (e.g. search your documents, get the time), sees the result, then answers.
3. **Speak** — turns the reply into natural speech and plays it.
4. **Memory** — remembers earlier turns in the session, so follow-ups work.

The model decides *when* to search your docs — retrieval is a tool it calls on
demand, not something forced on every question.

## The free stack

| Stage  | Tool | Runs where | Key needed? |
|--------|------|-----------|-------------|
| Speech-to-text | Groq `whisper-large-v3` | Cloud | Yes (free Groq key) |
| Brain (LLM)    | Groq `openai/gpt-oss-20b` | Cloud | Yes (same key) |
| Text-to-speech | `edge-tts` (Microsoft neural voices) | Cloud | No |
| Mic capture    | `sounddevice` + `soundfile` | Local | No |
| Embeddings (RAG) | `fastembed` (BAAI/bge-small-en) | Local | No |
| Document parsing | `pypdf` (PDFs), plain read (txt/md) | Local | No |

## Project layout

| File | Responsibility |
|------|----------------|
| `main.py` | The conversation loop; holds the memory list; wires the pieces together |
| `src/listen.py` | Record mic audio → transcribe with Whisper → return text |
| `src/knowledge.py` | Load + chunk + embed your documents; retrieve relevant snippets |
| `src/tools.py` | Tools the LLM can call: `search_documents`, `get_current_time` |
| `src/brain.py` | Talk to the LLM; run the tool-calling loop until it answers |
| `src/speak.py` | Turn text into speech and play it |
| `knowledge/` | Drop your `.txt`, `.md`, `.pdf` files here for the agent to answer over |
| `tests/` | Fast unit tests (network + mic are mocked, so they cost nothing) |
| `.env` | Your secret `GROQ_API_KEY` (git-ignored, never committed) |
| `.env.example` | Template showing what `.env` needs |

Each `src/` module hides its provider behind one small function, so any stage
can be swapped (e.g. a different LLM or a local Whisper) without touching the
others.

## Setup

1. Create the environment and install dependencies:
   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
2. Get a free key at https://console.groq.com/keys.
3. Copy `.env.example` to `.env` and paste your key:
   ```
   GROQ_API_KEY=gsk_your_key_here
   ```

## Run it

```powershell
.venv\Scripts\python.exe main.py
```

Each turn: press **Enter**, speak, press **Enter** again to stop. It transcribes,
answers, and speaks back. Say **"quit"** (or "exit"/"goodbye") to stop.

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
  or answers directly — a real agent, not a fixed pipeline. ✅ *(current state)*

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

- **Phase 5 — More tools + barge-in.** Add tools (web search, calculations) and
  let the user interrupt the agent while it's speaking, for natural back-and-forth.
- **Phase 6 — Evals.** Measure quality systematically (retrieval accuracy,
  answer correctness, latency) so improvements are provable, not guesses.
- **Phase 7 — Production hardening.** Persistent memory, history trimming,
  caching embeddings, a UI, streaming replies, logging, and error recovery.

## Design docs

- Spec: `docs/superpowers/specs/2026-09-22-voice-ai-agent-design.md`
- Phase 1 plan: `docs/superpowers/plans/2026-09-22-phase1-text-to-voice.md`
