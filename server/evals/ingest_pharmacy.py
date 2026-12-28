"""Turn your pharmacy recordings into harness clips (level 11).

You record each phrase in cs/pharmacy/phrases.json as a separate file, named by its id
(pharmacy0.m4a, pharmacy1.wav, ...; any format ffmpeg reads). Point this at the folder holding them:

    uv run python evals/ingest_pharmacy.py ~/Desktop/pharmacy_recordings

For each id in phrases.json it finds the matching recording, converts it to the harness format
(16 kHz mono 16-bit WAV, same as the learner clips), and writes cs/pharmacy/<id>.wav + <id>.txt
(the reference = the intended correct Czech). run_cs.py then loads them as level 11.
Re-run any time; it overwrites. Missing recordings are reported, not fatal.
"""
import json
import subprocess
import sys
import wave
from pathlib import Path

DST = Path(__file__).parent / "cs" / "pharmacy"
PHRASES = json.loads((DST / "phrases.json").read_text())
AUDIO_EXTS = (".m4a", ".wav", ".mp3", ".aac", ".caf", ".ogg", ".flac", ".mov", ".mp4")


def find_recording(src: Path, clip_id: str) -> Path | None:
    hits = [p for ext in AUDIO_EXTS for p in src.glob(f"{clip_id}{ext}")]
    return hits[0] if hits else None


def to_harness_wav(src_audio: Path, dst_wav: Path) -> None:
    # 16 kHz mono 16-bit PCM — matches cs/learner/*.wav exactly
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_audio),
         "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(dst_wav)],
        check=True,
    )


def main(src_dir: str) -> None:
    src = Path(src_dir).expanduser()
    if not src.is_dir():
        sys.exit(f"not a folder: {src}")
    done, missing = [], []
    for clip_id, text in PHRASES.items():
        rec = find_recording(src, clip_id)
        if rec is None:
            missing.append(clip_id)
            continue
        wav = DST / f"{clip_id}.wav"
        to_harness_wav(rec, wav)
        (DST / f"{clip_id}.txt").write_text(text.strip() + "\n")
        done.append(clip_id)

    # self-check: every written wav is really 16 kHz / mono / 16-bit, or the harness will mis-read it
    for clip_id in done:
        with wave.open(str(DST / f"{clip_id}.wav")) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), \
                f"{clip_id}.wav is not 16k/mono/16-bit"

    print(f"ingested {len(done)}: {', '.join(done) or '(none)'}")
    if missing:
        print(f"no recording found for: {', '.join(missing)}  "
              f"(name them <id>.<ext>, e.g. {missing[0]}.m4a)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: uv run python evals/ingest_pharmacy.py <folder-with-recordings>")
    main(sys.argv[1])
