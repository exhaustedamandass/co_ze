"""Guided recorder for the pharmacy clips — the convenient way to make level-11 audio.

For each phrase in cs/pharmacy/phrases.json it shows the text, you press Enter to start, speak it
(hesitate as much as you like — you control the length), press Enter to stop. It records straight
to cs/pharmacy/<id>.wav in the harness format (16 kHz mono 16-bit) and writes <id>.txt. No file
naming, no conversion. Uses ffmpeg's macOS mic input (avfoundation).

    uv run python evals/record_pharmacy.py                 # record all phrases
    uv run python evals/record_pharmacy.py pharmacy3        # re-record only these ids
    uv run python evals/record_pharmacy.py --list           # list mic devices (find the index)
    uv run python evals/record_pharmacy.py --device 1       # use a specific mic (default 0)

First run: macOS will ask to let your terminal use the microphone — allow it, then re-run.
Speak in your own natural accent; your real pronunciation is the point of the test.
"""
import json
import math
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

DST = Path(__file__).parent / "cs" / "pharmacy"
PHRASES = json.loads((DST / "phrases.json").read_text())


def _device_table() -> str:
    # avfoundation prints the device table to stderr
    r = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation",
                        "-list_devices", "true", "-i", ""],
                       stderr=subprocess.PIPE, text=True)
    return r.stderr


def list_devices() -> None:
    sys.stderr.write(_device_table())


def detect_mic() -> tuple[str, str]:
    """(index, name) of the preferred audio input: AirPods if present, else a built-in mic.

    Avoids loopback devices (e.g. 'Microsoft Teams Audio' at index 0). Indices restart at the
    'audio devices:' section, so only parse lines after it. Falls back to the first audio device.
    """
    import re
    in_audio, devices = False, []  # [(idx, name)] in listed order
    for line in _device_table().splitlines():
        if "audio devices:" in line:
            in_audio = True
            continue
        if not in_audio:
            continue
        m = re.search(r"\[(\d+)\]\s+(.*?)(?:\s+\[uid:|$)", line)
        if m:
            devices.append((m.group(1), m.group(2)))
    for pattern in (r"microphone|built.?in", r"airpods"):  # built-in mic first, then AirPods
        for idx, name in devices:
            if re.search(pattern, name, re.I):
                return idx, name
    return devices[0] if devices else ("0", "device 0")


def peak_dbfs(wav: Path) -> float:
    with wave.open(str(wav)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    peak = (np.abs(a).max() / 32768.0) if a.size else 0.0
    return 20 * math.log10(peak) if peak > 0 else -120.0


def trim_leading_silence(src: Path, dst: Path) -> None:
    # strip the dead air before the first sound (the mic-warmup gap), keep harness format
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
         "-af", "silenceremove=start_periods=1:start_threshold=-45dB:detection=peak",
         "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(dst)],
        check=True,
    )


def record_one(clip_id: str, text: str, device: str, warmup: float) -> bool:
    print(f"\n  say:  {text}")
    input("  [Enter] to START … ")
    raw = DST / f"{clip_id}.raw.wav"
    proc = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "avfoundation", "-i", f":{device}",
         "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(raw)],
        stdin=subprocess.PIPE,
    )
    if warmup:
        print(f"  waking mic ({warmup:.0f}s)…"); time.sleep(warmup)
    input("  🎙  SPEAK NOW — [Enter] to STOP … ")
    proc.communicate(input=b"q", timeout=10)  # 'q' tells ffmpeg to finalize the file
    if proc.returncode not in (0, 255) or not raw.exists() or raw.stat().st_size < 1000:
        print("  ✗ recording failed — try --list and pass the right --device")
        raw.unlink(missing_ok=True)
        return False

    wav = DST / f"{clip_id}.wav"
    trim_leading_silence(raw, wav)
    raw.unlink(missing_ok=True)

    peak = peak_dbfs(wav)
    with wave.open(str(wav)) as w:
        dur = w.getnframes() / w.getframerate()
    if peak < -40:
        print(f"  ⚠ almost silent (peak {peak:.0f} dBFS, {dur:.1f}s) — mic may not be live; redo")
    else:
        print(f"  ✓ heard you (peak {peak:.0f} dBFS, {dur:.1f}s)")
    print("  ▶ playing it back…")
    subprocess.run(["afplay", str(wav)])

    (DST / f"{clip_id}.txt").write_text(text.strip() + "\n")
    return input("  [Enter] keep, or type r to redo: ").strip().lower() != "r"


def main(argv: list[str]) -> None:
    if "--list" in argv:
        list_devices(); return
    if "--device" in argv:
        i = argv.index("--device"); device, name = argv[i + 1], f"device :{argv[i + 1]}"
        del argv[i:i + 2]
    else:
        device, name = detect_mic()  # prefer AirPods, then built-in; avoid loopback at index 0
    ids = argv or list(PHRASES)
    unknown = [i for i in ids if i not in PHRASES]
    if unknown:
        sys.exit(f"unknown id(s): {', '.join(unknown)}. Valid: {', '.join(PHRASES)}")
    warmup = 2.0 if "airpods" in name.lower() else 0.3  # AirPods need ~2s to switch into mic mode
    print(f"Recording {len(ids)} phrase(s) with mic: {name} (:{device}). Ctrl-C to quit.")
    for n, clip_id in enumerate(ids, 1):
        print(f"\n[{n}/{len(ids)}] {clip_id}")
        while not record_one(clip_id, PHRASES[clip_id], device, warmup):
            print("  redoing…")
    print(f"\nDone. Clips in {DST}. Next: uv run python evals/run_cs.py --configs remote_large --levels 11")


if __name__ == "__main__":
    main(sys.argv[1:])
