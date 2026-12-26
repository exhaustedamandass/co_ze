"""Build learner-hesitation clips from EvaldioData (non-native A2 Czech). Run with -I.
usage: python -I build_learner.py <EvaldioData-1.0.zip> <out_dir>

Cuts single candidate (non-native) utterances that are long and slow -- a learner still thinking --
so the metric is: does the pipeline keep the whole utterance as ONE turn (good: it waited) or close
early mid-utterance (bad: it would talk over the learner). Expected turns = 1 for every clip.

Audio is mono (examiner + candidate mixed), but the annotation labels every utterance with a speaker
(who=CAND_* / EXAM_*) and a start/end time, so we pick candidate utterances with a clean silent onset
(no examiner speech in the lead-in) -- no channel bleed. Reference text = clean annotation tokens.
"""
import re
import subprocess
import sys
import zipfile
from pathlib import Path

zip_path, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
U = re.compile(r'<u start="([\d.]+)" end="([\d.]+)" who="([^"]+)"[^>]*>(.*?)</u>', re.S)
TOK = re.compile(r'<tok[^>]*?(?:upos="([^"]*)")?[^>]*>([^<]+)</tok>')

# hesitation thresholds (tuned to EvaldioData A2 candidate utterances)
MIN_DUR, MIN_TOK, MAX_TOK, MIN_RATE, MIN_GAP = 6.0, 5, 16, 0.6, 0.35  # MIN_GAP: silence before+after


def utts(xml):
    out = []
    for s, e, who, body in U.findall(xml):
        toks = [(up, w.strip()) for up, w in TOK.findall(body)]
        words = [w for up, w in toks if up != "PUNCT"]
        out.append((float(s), float(e), who, words))
    return sorted(out, key=lambda x: x[0])


def recording_of(xml_name):  # UJOP-A2-221205_11-task3-from_whisperX-AP.xml -> UJOP-A2-221205_11-task3
    return re.sub(r"-from_[^.]+\.xml$", "", xml_name)


zf = zipfile.ZipFile(zip_path)
xmls = [n for n in zf.namelist() if n.endswith(".xml") and "/teitok/" in n]
# one annotation per recording: prefer whisperX (forced-aligned), then mixed, then scratch
pref = {"whisperX": 0, "mixed": 1, "scratch": 2}
best = {}
for n in xmls:
    rec = recording_of(Path(n).name)
    src = re.search(r"from_(\w+)-", n)
    rank = pref.get(src.group(1) if src else "", 3)
    if rec not in best or rank < best[rec][0]:
        best[rec] = (rank, n)

picks = []  # (recording, start, end, text)
for rec, (_, n) in sorted(best.items()):
    us = utts(zf.read(n).decode("utf-8", "replace"))
    for i, (s, e, who, words) in enumerate(us):
        if not who.startswith("CAND"):
            continue
        dur, nt = e - s, len(words)
        if not (dur >= MIN_DUR and MIN_TOK <= nt <= MAX_TOK and dur / nt >= MIN_RATE):
            continue
        prev_end = us[i - 1][1] if i else 0.0
        next_start = us[i + 1][0] if i + 1 < len(us) else 1e9
        if s - prev_end < MIN_GAP or next_start - e < MIN_GAP:  # silence both sides: no examiner bleed
            continue
        picks.append((rec, s, e, " ".join(words)))
        break  # one clip per recording, for speaker variety


def cut(rec, s, e, dst):
    mp3 = f"EvaldioData-1.0/recordings/{rec}.mp3"
    tmp = out / f"_{rec}.mp3"
    tmp.write_bytes(zf.read(mp3))
    subprocess.run(["ffmpeg", "-y", "-ss", f"{s-0.2:.2f}", "-to", f"{e+0.25:.2f}",
                    "-i", str(tmp), "-ar", "16000", "-ac", "1", str(dst)],
                   check=True, capture_output=True)  # fmt: skip
    tmp.unlink()


print(f"hesitation clips found: {len(picks)} (taking up to 8)")
for i, (rec, s, e, txt) in enumerate(picks[:8]):
    name = f"learner{i}_{rec.split('-')[-2]}"  # e.g. learner0_221205_11
    cut(rec, s, e, out / f"{name}.wav")
    (out / f"{name}.txt").write_text(txt + "\n")
    print(f"  {name}: {e-s:.1f}s, {len(txt.split())} words ({(e-s)/len(txt.split()):.1f}s/word)")
    print(f"    {txt[:80]}")
print(f"wrote {min(len(picks),8)} clips to {out}")
