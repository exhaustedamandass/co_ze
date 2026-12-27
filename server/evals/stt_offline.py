"""Offline STT accuracy: transcribe each learner clip as a WHOLE file, no VAD/pipeline/playback,
so the result is deterministic and decoupled from turn-taking. Answers "which model hears accented
Czech better" without the real-time harness's timing noise.

    uv run python evals/stt_offline.py                  # turbo vs large-v3
    uv run python evals/stt_offline.py --models LARGE_V3_TURBO,LARGE_V3,LARGE_V3_TURBO_Q4 -v
"""

import argparse
import time
from pathlib import Path

import mlx_whisper
import numpy as np
from pipecat.services.whisper.stt import MLXModel

from run_cs import HERE, _read_wav, chars, words, wer  # reuse loaders + scorers

# scoring self-check: a ref against itself must be a perfect match
assert wer(words("a b c"), words("a b c")) == 0 and wer(chars("ab"), chars("xy")) == 1.0


def load_learner() -> list[dict]:
    clips = []
    for wav in sorted((HERE / "learner").glob("*.wav")):
        txt = wav.with_suffix(".txt")
        if txt.exists():
            clips.append({"id": wav.stem, "ref": txt.read_text().strip(),
                          "audio": (_read_wav(wav).astype(np.float32) / 32768.0)})  # mlx wants float32
    return clips


# Whisper's default temperature-fallback schedule: retry hotter when a decode is degenerate
# (low avg_logprob). pipecat's run_stt passes scalar 0.0, which DISABLES this; without it
# large-v3 collapses learner6 to "..." (see learner6_dig). Pass the tuple to get real fallback.
FALLBACK = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def transcribe(model: str, audio: np.ndarray, temperature=FALLBACK, prompt: str | None = None) -> str:
    kw = {"initial_prompt": prompt} if prompt else {}
    out = mlx_whisper.transcribe(audio, path_or_hf_repo=MLXModel[model].value,
                                 language="cs", temperature=temperature, **kw)
    return out["text"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="LARGE_V3_TURBO,LARGE_V3")
    ap.add_argument("--prompt", default=None, help="Whisper initial_prompt (domain biasing)")
    ap.add_argument("-v", "--verbose", action="store_true", help="print ref/hyp text")
    args = ap.parse_args()
    models = args.models.split(",")
    clips = load_learner()
    for m in models:  # warm each model once so timings exclude the one-off model load
        transcribe(m, clips[0]["audio"], prompt=args.prompt)

    scores = {m: [] for m in models}  # m -> [(wer, cer), ...]
    secs = {m: [] for m in models}
    for c in clips:
        hyps = {}
        for m in models:
            t = time.perf_counter()
            hyps[m] = transcribe(m, c["audio"], prompt=args.prompt)
            secs[m].append(time.perf_counter() - t)
        print(f"\n{c['id']}  ({len(c['audio'])/16000:.1f}s audio)")
        print(f"  ref  : {c['ref']}")
        for m in models:
            w = wer(words(c["ref"]), words(hyps[m]))
            cr = wer(chars(c["ref"]), chars(hyps[m]))
            scores[m].append((w, cr))
            print(f"  {m:<16} WER {w:>4.0%}  CER {cr:>4.0%}  {secs[m][-1]:>5.2f}s"
                  + (f"  | {hyps[m]}" if args.verbose else ""))

    print(f"\n##### MEAN (offline, deterministic, {len(clips)} clips, warm)")
    print(f"{'model':<18}{'WER':>6}{'CER':>6}{'sec/clip':>10}")
    for m in models:
        ws, cs_ = zip(*scores[m])
        print(f"{m:<18}{np.mean(ws):>6.0%}{np.mean(cs_):>6.0%}{np.mean(secs[m]):>9.2f}s")


if __name__ == "__main__":
    main()
