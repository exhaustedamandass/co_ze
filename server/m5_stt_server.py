# /// script
# requires-python = ">=3.10"
# dependencies = ["mlx-whisper", "fastapi", "uvicorn", "python-multipart", "numpy"]
# ///
"""OpenAI-compatible Whisper transcription server — faithful mlx large-v3 + temperature fallback,
fixed to Czech. Runs on the M5 (Apple Silicon only). Pipecat's stock OpenAISTTService, pointed at
this over the SSH tunnel, is the client — so all the segment buffering lives in pipecat, not here.

Deploy + run on the STT host ($STT_HOST, e.g. user@host.local):
    scp m5_stt_server.py "$STT_HOST":~/co_ze_stt/
    ssh "$STT_HOST" '~/.local/bin/uv run ~/co_ze_stt/m5_stt_server.py'   # serves 127.0.0.1:8123
Then tunnel it to the front-end Mac:
    ssh -N -L 8123:localhost:8123 "$STT_HOST"
"""
import io
import os
import wave

import mlx_whisper
import numpy as np
import uvicorn
from fastapi import FastAPI, File, UploadFile

REPO = os.getenv("STT_REPO", "mlx-community/whisper-large-v3-mlx")
PORT = int(os.getenv("STT_PORT", "8123"))
FALLBACK = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)  # retry hotter on degenerate decode (see learner6)

app = FastAPI()


def _decode(wav_bytes: bytes) -> np.ndarray:
    """WAV bytes (any rate, mono/stereo) -> float32 mono 16 kHz, as mlx_whisper wants."""
    with wave.open(io.BytesIO(wav_bytes)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(axis=1)
        rate = w.getframerate()
    if rate != 16000:
        x = np.interp(np.arange(0, len(x), rate / 16000), np.arange(len(x)), x)
    return (x / 32768.0).astype(np.float32)


@app.get("/health")
def health():
    return {"ok": True, "model": REPO}


@app.post("/v1/audio/transcriptions")
async def transcriptions(file: UploadFile = File(...)):
    # OpenAI Audio API shape: multipart 'file' in, {"text": ...} out. Decode params are fixed
    # here (cs + fallback) so the client can't weaken them.
    audio = _decode(await file.read())
    out = mlx_whisper.transcribe(audio, path_or_hf_repo=REPO, language="cs", temperature=FALLBACK)
    return {"text": out["text"].strip()}


if __name__ == "__main__":
    mlx_whisper.transcribe(np.zeros(16000, np.float32), path_or_hf_repo=REPO, language="cs")  # warm/load
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
