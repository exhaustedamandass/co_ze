"""Build lean turn-taking clips from PDTSC z-layer timing. Run with -I.
usage: python -I build_dialog.py <zdata_dir> <zip_path> <out_dir>
Picks real single-speaker passages with (a) one natural mid-utterance pause -> expect 1 turn,
(b) one long gap between utterances -> expect 2 turns. Cuts left channel (the annotated speaker)
to 16 kHz mono. Reference text is the z-layer tokens lowercased (ASR orthography -> indicative only;
clean WER is owned by the FLEURS level-8 set). Turn count is the real metric here.
"""
import gzip
import re
import subprocess
import sys
from pathlib import Path

zdir, zip_path, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
TOK = re.compile(r'<token[^>]*start_time="([\d:.]+)"[^>]*end_time="([\d:.]+)"[^>]*>([^<]+)</token>')


def secs(t):  # "HH:MM:SS.cc" -> float seconds
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def tokens(gzpath):
    xml = gzip.open(gzpath, "rt", encoding="utf-8", errors="replace").read()
    out = []
    for a, b, w in TOK.findall(xml):
        s, e = secs(a), secs(b)
        if e >= s:
            out.append((s, e, w.strip()))
    return out  # already in document order


def gaps(toks):  # inter-token silence
    return [(toks[i + 1][0] - toks[i][1]) for i in range(len(toks) - 1)]


def window_ok(toks, i, j, big_lo, big_hi, other_max, min_side):
    """tokens[i..j] form one window with exactly one gap in [big_lo,big_hi], all others < other_max,
    and >= min_side seconds of speech on each side of that big gap."""
    g = gaps(toks)
    big = [k for k in range(i, j) if big_lo <= g[k] <= big_hi]
    if len(big) != 1:
        return None
    k = big[0]
    if any(g[x] >= other_max and x != k for x in range(i, j)):
        return None
    left = toks[k][1] - toks[i][0]
    right = toks[j][1] - toks[k + 1][0]
    if left < min_side or right < min_side:
        return None
    return k


def find(toks, dur_lo, dur_hi, big_lo, big_hi, other_max, min_side, want):
    """slide a window of ~dur seconds; yield (start,end,text,gapdur) candidates."""
    hits = []
    n = len(toks)
    for i in range(n):
        for j in range(i + 2, n):
            d = toks[j][1] - toks[i][0]
            if d < dur_lo:
                continue
            if d > dur_hi:
                break
            k = window_ok(toks, i, j, big_lo, big_hi, other_max, min_side)
            if k is not None:
                text = " ".join(w for _, _, w in toks[i : j + 1]).lower()
                hits.append((toks[i][0], toks[j][1], text, round(gaps(toks)[k], 2)))
                break  # one window per start
        if len(hits) >= want:
            break
    return hits


def cut(dialogue, start, end, dst):
    og = out / f"_{dialogue}.ogg"
    if not og.exists():
        subprocess.run(["unzip", "-o", "-j", zip_path, f"PDTSC-2.0/data/{dialogue}.ogg",
                        "-d", str(out)], check=True, capture_output=True)  # fmt: skip
        (out / f"{dialogue}.ogg").rename(og)
    subprocess.run(["ffmpeg", "-y", "-ss", f"{start-0.2:.2f}", "-to", f"{end+0.3:.2f}",
                    "-i", str(og), "-ar", "16000", "-af", "pan=mono|c0=c0", str(dst)],
                   check=True, capture_output=True)  # fmt: skip


# scan dialogues; collect pause-clips (1 turn) and twoturn-clips (2 turns) from distinct dialogues
pause, two = [], []
for gz in sorted(zdir.glob("*.zdata.gz")):
    dia = gz.name.replace(".zdata.gz", "")
    toks = tokens(gz)
    if len(toks) < 20:
        continue
    if len(pause) < 3:
        for s, e, txt, g in find(toks, 7, 12, 0.6, 1.3, 0.45, 2.0, 1):
            pause.append((dia, s, e, txt, g))
            break
    if len(two) < 2:
        for s, e, txt, g in find(toks, 9, 16, 3.0, 6.0, 1.2, 2.0, 1):
            two.append((dia, s, e, txt, g))
            break
    if len(pause) >= 3 and len(two) >= 2:
        break

print(f"pause candidates: {len(pause)}  two-turn candidates: {len(two)}")
n = 0
for kind, lst, turns in (("pause", pause, 1), ("two", two, 2)):
    for idx, (dia, s, e, txt, g) in enumerate(lst):
        name = f"{kind}{idx}_{dia}"
        wav = out / f"{name}.wav"
        cut(dia, s, e, wav)
        (out / f"{name}.txt").write_text(txt + "\n")
        (out / f"{name}.turns").write_text(str(turns))
        print(f"  {name}: {e-s:.1f}s window, gap {g}s -> expect {turns} turn(s)")
        print(f"    text: {txt[:90]}")
        n += 1
# clean extracted ogg temporaries
for f in out.glob("_*.ogg"):
    f.unlink()
print(f"wrote {n} clips to {out}")
