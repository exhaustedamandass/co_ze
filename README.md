# co_ze — a local Czech voice agent for language learners

> Practise real Czech conversations out loud with a patient, fully-local voice partner —
> starting at the pharmacy. No cloud, no API keys, nothing leaves your own hardware.

![100% local](https://img.shields.io/badge/100%25-local-2ea44f)
![Python 3.13](https://img.shields.io/badge/Python-3.13-3776ab)
![built on Pipecat](https://img.shields.io/badge/built%20on-Pipecat-6e4aff)
![macOS Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon-000000)

Most voice assistants are tuned for fluent native speakers talking to a fast cloud model.
**co_ze is built for the opposite:** a beginner speaking slow, accented, imperfect Czech who
needs a partner that *waits for them to finish a thought* and replies in simple words. It
role-plays everyday situations — a pharmacy visit first — and runs entirely on Apple Silicon.

## Design priorities (the order matters)

Every design choice falls out of four priorities, ranked:

1. **Don't talk over a learner who is still thinking.** A beginner pauses mid-sentence to hunt
   for a word — the agent must not mistake that pause for "your turn."
2. **Understand accented, imperfect Czech.** The input is A2-level, mispronounced, hesitant.
3. **Reply in correct, *simple* Czech.** Short, formal (vykání), one idea at a time.
4. **Reply quickly** — but never at the cost of #1.

## Pipeline

```
🎤 mic
   → Silero VAD              stop_secs = 0.6
   → Whisper large-v3 (cs)   on a 2nd Mac over SSH · local turbo fallback (STT_LOCAL=1)
   → turn aggregator         Smart Turn v3 (5 s window) + speech-timeout · ALL must agree
   → Ollama aya-expanse:32b  simple, formal Czech · one short sentence
   → Piper TTS               cs_CZ-jirka-medium
🔊 speaker
```

The **turn aggregator** is the heart of the project: the agent takes the floor only when *every*
stop-strategy agrees the learner has actually finished — which is what keeps it from interrupting.

## Results at a glance

| Area | Result | Sample |
|---|---|---|
| **Turn-taking** | Real mid-sentence hesitations held as **one** turn; genuine long pauses still split | real PDTSC speech |
| **STT, accented** | large-v3 roughly **halves** WER vs turbo (27% vs 44%) | 8 L2-learner clips |
| **STT, in-domain** | **17% WER · 6% CER** | 8 self-recorded pharmacy phrases |
| **LLM latency** | first token in **~0.3 s** (streams straight into TTS) | aya-expanse:32b, warm |

Small samples, honestly caveated — see the full write-up with method, a pipeline diagram, and
every caveat: **[`server/evals/results/findings.html`](server/evals/results/findings.html)**.

## Quickstart

**Requirements:** macOS on Apple Silicon · [`uv`](https://docs.astral.sh/uv/) ·
[Ollama](https://ollama.com) with `ollama pull aya-expanse:32b`.

```bash
cd server
uv sync
STT_LOCAL=1 uv run bot.py      # single machine (local Whisper); then open http://localhost:7860
```

Drop `STT_LOCAL=1` to use a remote STT server on a second Mac (see `m5_stt_server.py`) — this keeps
the front-end machine free for audio capture, VAD and Smart Turn while the heavier Whisper runs
elsewhere.

## Evaluate

The eval replays real Czech speech through the actual VAD → STT → turn chain and scores word error
rate, turn count, and end-of-speech latency.

```bash
cd server
uv run python evals/run_cs.py --list                         # list timing configs
uv run python evals/run_cs.py                                 # synthetic snippets (levels 1–7)
uv run python evals/run_cs.py --levels 8 --configs current    # real STT WER (FLEURS)
uv run python evals/run_cs.py --levels 9 --configs current    # real turn-taking (PDTSC)
```

### Regenerating the real-speech test sets

Audio is git-ignored (regenerable, and PDTSC is non-commercially licensed):

```bash
cd server
# STT set (FLEURS cs_cz, CC-BY) -> evals/cs/real/
uv run --with datasets --with soundfile python evals/fetch_fleurs.py

# Turn-taking set (PDTSC 2.0, CC BY-NC-SA — download the 1.97 GB zip from
# https://hdl.handle.net/11234/1-3189 first) -> evals/cs/dialog/
python3 -I evals/build_dialog.py <zdata_dir> <PDTSC-2.0.zip> evals/cs/dialog
```

## Built on

[Pipecat](https://github.com/pipecat-ai/pipecat) ·
[Silero VAD](https://github.com/snakers4/silero-vad) ·
[Whisper](https://github.com/openai/whisper) (via [MLX](https://github.com/ml-explore/mlx-examples/tree/main/whisper)) ·
[Piper](https://github.com/rhasspy/piper) ·
[aya-expanse](https://ollama.com/library/aya-expanse)

## License

Agent code and eval scripts are the project's own. The LLM (aya-expanse) is CC-BY-NC, and the PDTSC
turn-taking clips are CC BY-NC-SA 4.0 and are **not** committed; FLEURS is CC-BY. **Non-commercial use.**
