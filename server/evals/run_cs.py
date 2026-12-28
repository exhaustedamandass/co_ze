"""Czech turn-taking / STT eval: replays synthetic (or real) Czech speech through the bot's real
VAD -> STT -> turn-strategy chain and scores word error rate, turn count and end-of-speech latency.

    uv run python evals/run_cs.py                       # default configs
    uv run python evals/run_cs.py --configs turbo_vad02,current
    uv run python evals/run_cs.py --levels 1,2,3        # subset
    uv run python evals/run_cs.py --list

Real recordings: drop `name.wav` (any rate, mono/stereo) + `name.txt` (expected text) into
evals/cs/real/ (level 8, clean WER, one turn each) or evals/cs/dialog/ (level 9, turn-taking;
add `name.turns` with the expected turn count, default 1).
"""

import argparse
import asyncio
import json
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
from loguru import logger

HERE = Path(__file__).parent / "cs"
SR = 16000
TAIL_SECS = 12.0  # silence after each snippet so late STT fragments land in its window
WARMUP_TAIL_SECS = 30.0  # first Whisper call loads the model; keep that out of the scored windows
PIPER_MODEL = Path.home() / ".cache/pipecat/piper/cs_CZ-jirka-medium.onnx"


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(axis=1)
        rate = w.getframerate()
    if rate != SR:  # shortcut: linear interpolation, fine for speech, upgrade to soxr if needed
        x = np.interp(np.arange(0, len(x), rate / SR), np.arange(len(x)), x)
    return x.astype(np.int16)


def _synth(text: str) -> np.ndarray:
    out = HERE / "audio" / "_tmp.wav"
    out.parent.mkdir(exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "piper", "-m", str(PIPER_MODEL), "-f", str(out)],
        input=text.encode(),
        check=True,
        capture_output=True,
    )
    return _read_wav(out)


def load_snippets(levels: set[int] | None) -> list[dict]:
    items = json.loads((HERE / "snippets.json").read_text())
    for it in items:
        cache = HERE / "audio" / f"{it['id']}.npy"
        if not cache.exists():
            chunks = [
                _synth(p) if isinstance(p, str) else np.zeros(int(p * SR), np.int16)
                for p in it["parts"]
            ]
            cache.parent.mkdir(exist_ok=True)
            np.save(cache, np.concatenate(chunks))
        it["audio"] = np.load(cache)
        it["text"] = " ".join(p for p in it["parts"] if isinstance(p, str))
    for sub, lvl in (("real", 8), ("dialog", 9), ("learner", 10), ("pharmacy", 11)):  # 8: WER; 9: turn-taking; 10: learner-hesitation; 11: self-recorded pharmacy scenario (#5 mispronunciation)
        for wav in sorted((HERE / sub).glob("*.wav")):
            txt, tf = wav.with_suffix(".txt"), wav.with_suffix(".turns")
            if txt.exists():
                items.append(
                    {"id": f"{sub}_{wav.stem}", "level": lvl, "audio": _read_wav(wav),
                     "turns": int(tf.read_text()) if tf.exists() else 1,
                     "text": txt.read_text().strip()}
                )  # fmt: skip
    return [it for it in items if it["level"] == 0 or levels is None or it["level"] in levels]


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def chars(text: str) -> list[str]:  # for CER: char-level, whitespace/case stripped
    return list(re.sub(r"\s+", "", text.lower()))


def wer(ref: list[str], hyp: list[str]) -> float:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1] / max(len(ref), 1)


async def run_config(name: str, cfg: dict, snippets: list[dict]) -> list[dict]:
    from pipecat.frames.frames import EndFrame, Frame, InputAudioRawFrame, StartFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.task import PipelineParams
    from pipecat.pipeline.worker import PipelineWorker
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
    from pipecat.services.whisper.stt import MLXModel
    from pipecat.workers.runner import WorkerRunner

    sys.path.insert(0, str(Path(__file__).parent.parent))  # server/ holds bot.py
    import bot

    # Timeline: 1s lead-in, then each snippet followed by TAIL_SECS of silence.
    starts, ends, pcm, t = [], [], [np.zeros(SR, np.int16)], 1.0
    for s in snippets:
        starts.append(t)
        ends.append(t + len(s["audio"]) / SR)
        tail = WARMUP_TAIL_SECS if s["level"] == 0 else TAIL_SECS
        pcm += [s["audio"], np.zeros(int(tail * SR), np.int16)]
        t = ends[-1] + tail
    audio = np.concatenate(pcm).tobytes()

    stops: list[tuple[float, str, str]] = []  # (seconds since start, strategy, transcript)
    clock = {}

    class Feeder(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection):
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)
            if isinstance(frame, StartFrame):
                self.create_task(self._feed())

        async def _feed(self):
            await asyncio.sleep(0.5)
            clock["t0"] = time.monotonic()
            step = int(SR * 0.02) * 2  # 20 ms of int16
            for i in range(0, len(audio), step):
                await self.push_frame(InputAudioRawFrame(audio[i : i + step], SR, 1))
                await asyncio.sleep(max(0, clock["t0"] + (i / step + 1) * 0.02 - time.monotonic()))
            await worker.queue_frames([EndFrame()])

    stt = (bot.make_remote_stt(ttfs_p99=cfg.get("ttfs", bot.STT_TTFS_P99)) if cfg.get("remote")
           else bot.make_stt(MLXModel[cfg["model"]], cfg.get("ttfs", bot.STT_TTFS_P99)))
    user_agg, _ = LLMContextAggregatorPair(
        LLMContext(), user_params=bot.make_user_params(
            cfg["vad_stop"], cfg["speech_timeout"],
            cfg.get("smart_turn_stop", bot.SMART_TURN_STOP_SECS))
    )

    @user_agg.event_handler("on_user_turn_stopped")
    async def _stopped(aggregator, strategy, message):
        stops.append((time.monotonic() - clock["t0"], type(strategy).__name__, message.content or ""))

    worker = PipelineWorker(
        Pipeline([Feeder(), stt, user_agg]), params=PipelineParams(audio_in_sample_rate=SR)
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await runner.run()

    # clock["t0"] is when audio started; timeline offsets are relative to it.
    results = []
    for i, s in enumerate(snippets):
        lo, hi = starts[i], starts[i + 1] if i + 1 < len(snippets) else 1e9
        # empty turns (VAD fired, Whisper returned nothing) carry no text, so don't count them
        mine = [(ts, st, tx) for ts, st, tx in stops if lo <= ts < hi and tx.strip()]
        hyp = " ".join(tx for _, _, tx in mine)
        results.append(
            {
                "id": s["id"], "level": s["level"], "expected_turns": s["turns"],
                "turns": len(mine), "hyp": hyp, "ref": s["text"],
                "wer": wer(words(s["text"]), words(hyp)),
                "cer": wer(chars(s["text"]), chars(hyp)),  # less-harsh: partial credit for near-miss words
                "latency": (mine[-1][0] - ends[i]) if mine else None,
                "strategies": [st for _, st, _ in mine],
            }
        )  # fmt: skip
    return results


CONFIGS = {
    "q4_vad02": dict(model="LARGE_V3_TURBO_Q4", vad_stop=0.2, speech_timeout=None),
    "turbo_vad02": dict(model="LARGE_V3_TURBO", vad_stop=0.2, speech_timeout=None),
    "turbo_vad06": dict(model="LARGE_V3_TURBO", vad_stop=0.6, speech_timeout=None),
    "current": dict(model="LARGE_V3_TURBO", vad_stop=0.6, speech_timeout=1.0),
    "st3": dict(model="LARGE_V3_TURBO", vad_stop=0.6, speech_timeout=1.0, smart_turn_stop=3.0),
    "st5": dict(model="LARGE_V3_TURBO", vad_stop=0.6, speech_timeout=1.0, smart_turn_stop=5.0),
    "vad06_to15": dict(model="LARGE_V3_TURBO", vad_stop=0.6, speech_timeout=1.5),
    "vad06_to20": dict(model="LARGE_V3_TURBO", vad_stop=0.6, speech_timeout=2.0),
    "large_current": dict(model="LARGE_V3", vad_stop=0.6, speech_timeout=1.0),
    "remote_large": dict(model="LARGE_V3_TURBO", vad_stop=0.6, speech_timeout=1.0, remote=True),  # large-v3 on the M5 via tunnel; needs server + ssh -L up
    "vad08_to15": dict(model="LARGE_V3_TURBO", vad_stop=0.8, speech_timeout=1.5),
    "vad08_none": dict(model="LARGE_V3_TURBO", vad_stop=0.8, speech_timeout=None),
    "vad10_to15": dict(model="LARGE_V3_TURBO", vad_stop=1.0, speech_timeout=1.5),
    "vad10_none": dict(model="LARGE_V3_TURBO", vad_stop=1.0, speech_timeout=None),
    "p25_st_to10": dict(model="LARGE_V3_TURBO", vad_stop=0.6, speech_timeout=1.0, ttfs=2.5),
    "p25_st_only": dict(model="LARGE_V3_TURBO", vad_stop=0.6, speech_timeout=None, ttfs=2.5),
    "p25_to15": dict(model="LARGE_V3_TURBO", vad_stop=0.6, speech_timeout=1.5, ttfs=2.5),
    "p35_st_only": dict(model="LARGE_V3_TURBO", vad_stop=0.6, speech_timeout=None, ttfs=3.5),
    "vad06_to25": dict(model="LARGE_V3_TURBO", vad_stop=0.6, speech_timeout=2.5),
    "vad06_to30": dict(model="LARGE_V3_TURBO", vad_stop=0.6, speech_timeout=3.0),
}


def report(name: str, res: list[dict], verbose: bool):
    res = [r for r in res if r["level"] != 0]
    print(f"\n=== {name}: {CONFIGS[name]}")
    print(f"{'id':<18}{'lvl':>4}{'WER':>7}{'CER':>6}{'turns':>8}{'latency':>9}")
    for r in res:
        lat = f"{r['latency']:.1f}s" if r["latency"] is not None else "-"
        ok = "" if r["turns"] == r["expected_turns"] else "  <-- turns"
        print(
            f"{r['id']:<18}{r['level']:>4}{r['wer']:>7.0%}{r['cer']:>6.0%}{r['turns']:>4}/{r['expected_turns']:<3}{lat:>9}{ok}"
        )
        if verbose:
            print(f"    ref: {r['ref']}\n    hyp: {r['hyp']}")
            print(f"    closed by: {r.get('strategies')}")
    lat = [r["latency"] for r in res if r["latency"] is not None]
    print(
        f"MEAN WER {np.mean([r['wer'] for r in res]):.0%} | "
        f"CER {np.mean([r['cer'] for r in res]):.0%} | "
        f"turn-count correct {np.mean([r['turns'] == r['expected_turns'] for r in res]):.0%} | "
        f"mean latency {np.mean(lat):.1f}s"
    )  # fmt: skip


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="turbo_vad02,current")
    ap.add_argument("--levels", default=None, help="comma list, e.g. 1,2,6")
    ap.add_argument("-v", "--verbose", action="store_true", help="print ref/hyp text")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--repeat", type=int, default=1, help="runs per config, averaged")
    args = ap.parse_args()
    if args.list:
        print("\n".join(f"{k}: {v}" for k, v in CONFIGS.items()))
        return
    import os
    logger.remove()  # keep output to the report; set LOGURU_LEVEL via code if debugging
    if os.environ.get("CO_ZE_DEBUG"):
        logger.add(sys.stderr, level="DEBUG")
    levels = {int(x) for x in args.levels.split(",")} if args.levels else None
    snippets = load_snippets(levels)
    summary = []
    for name in args.configs.split(","):
        runs = []
        for _ in range(args.repeat):
            res = await run_config(name, CONFIGS[name], snippets)
            report(name, res, args.verbose)
            runs.append([r for r in res if r["level"] != 0])
        flat = [r for run in runs for r in run]
        lat = [r["latency"] for r in flat if r["latency"] is not None]
        bad = sorted({r["id"] for r in flat if r["turns"] != r["expected_turns"]})
        summary.append((
            name, np.mean([r["wer"] for r in flat]), np.mean([r["cer"] for r in flat]),
            np.mean([r["turns"] == r["expected_turns"] for r in flat]),
            np.mean(lat), bad,
        ))  # fmt: skip
    print(f"\n##### SUMMARY ({args.repeat} runs each)")
    print(f"{'config':<16}{'WER':>6}{'CER':>6}{'turns ok':>10}{'latency':>9}  misses")
    for n, w, c, t, l, bad in summary:
        print(f"{n:<16}{w:>6.0%}{c:>6.0%}{t:>10.0%}{l:>8.1f}s  {','.join(bad)}")


if __name__ == "__main__":
    asyncio.run(main())
