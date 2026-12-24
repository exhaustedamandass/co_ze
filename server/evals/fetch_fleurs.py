"""Download ~25 FLEURS cs_cz test clips into evals/cs/real/ as 16 kHz mono wav + normalized txt.
These are the real-speech STT (WER) set, level 8. FLEURS is CC-BY.
Run from server/:  uv run --with datasets --with soundfile python evals/fetch_fleurs.py
"""
import io
import re
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

OUT = Path(__file__).parent / "cs" / "real"
OUT.mkdir(parents=True, exist_ok=True)
WANT = 25
DIGIT = re.compile(r"\d")

ds = load_dataset("google/fleurs", "cs_cz", split="test", streaming=True)
ds = ds.cast_column("audio", Audio(decode=False))  # keep raw bytes; decode w/ soundfile (no torchcodec)

n = 0
for ex in ds:
    if n >= WANT:
        break
    tr = ex["transcription"].strip()
    if DIGIT.search(tr):  # skip clips whose normalized text still has digits
        continue
    arr, sr = sf.read(io.BytesIO(ex["audio"]["bytes"]), dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    dur = len(arr) / sr
    if not (3.0 <= dur <= 10.0):  # prefer 3-10s
        continue
    if sr != 16000:  # FLEURS is 16kHz; resample defensively
        arr = np.interp(np.arange(0, len(arr), sr / 16000), np.arange(len(arr)), arr)
    pcm = np.clip(arr * 32768.0, -32768, 32767).astype(np.int16)
    name = f"fleurs_{n:02d}"
    with wave.open(str(OUT / f"{name}.wav"), "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())
    (OUT / f"{name}.txt").write_text(tr + "\n")
    print(f"{name}  {dur:4.1f}s  {tr[:70]}")
    n += 1

print(f"\nwrote {n} clips to {OUT}")
