# co_ze — local Czech voice agent

A fully local, Czech-speaking voice agent built on [Pipecat](https://github.com/pipecat-ai/pipecat),
focused on **smart turn-taking** — deciding when the user has actually finished speaking.

**Pipeline:** mic → Silero VAD → Whisper MLX (large-v3-turbo, `cs`) → user-turn aggregator
(Smart Turn v3 + speech-timeout) → Ollama `llama3.1:8b` → Piper TTS (`cs_CZ-jirka-medium`) → speaker.

See [`server/evals/results/findings.html`](server/evals/results/findings.html) for the full
analysis, a pipeline diagram, benchmark results, and component links.

## Requirements

- macOS on Apple Silicon (Whisper runs via MLX)
- [`uv`](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com) running, with the model: `ollama pull llama3.1:8b`

## Run the agent

```bash
cd server
uv sync
uv run bot.py          # then open http://localhost:7860
```

## Evaluate

The eval replays Czech speech through the real VAD → STT → turn-strategy chain and scores
word error rate, turn count, and end-of-speech latency.

```bash
cd server
uv run python evals/run_cs.py --list                 # list timing configs
uv run python evals/run_cs.py                         # synthetic snippets (levels 1-7)
uv run python evals/run_cs.py --levels 8 --configs current   # real STT WER (FLEURS)
uv run python evals/run_cs.py --levels 9 --configs current   # real turn-taking (PDTSC)
```

### Regenerating the real-speech test sets

Audio clips are git-ignored (regenerable, and PDTSC is non-commercially licensed). To rebuild:

```bash
cd server
# STT set (FLEURS cs_cz, CC-BY) -> evals/cs/real/
uv run --with datasets --with soundfile python evals/fetch_fleurs.py

# Turn-taking set (PDTSC 2.0, CC BY-NC-SA — download the 1.97 GB zip from
# https://hdl.handle.net/11234/1-3189 first) -> evals/cs/dialog/
python3 -I evals/build_dialog.py <zdata_dir> <PDTSC-2.0.zip> evals/cs/dialog
```

## License note

The eval scripts and agent code are the project's own. The PDTSC-derived turn-taking clips are
CC BY-NC-SA 4.0 (non-commercial) and are **not** committed; FLEURS is CC-BY.
