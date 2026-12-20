"""Print one line per rollout log, read only from logs/roll_*.txt and the JSONL each one names."""
import glob, json, re, collections
paths = collections.Counter()
for t in sorted(glob.glob("logs/roll_*.txt")):
    s = open(t, errors="replace").read()
    m = re.search(r"per-episode log: (\S+\.jsonl)", s)
    if not m: print(t, "no jsonl yet"); continue
    paths[m.group(1)] += 1
    r = [json.loads(l) for l in open(m.group(1)) if l.strip()]
    if not r: print(t, "just started"); continue
    h, e = r[0], r[1:]
    fails = [x["episode"] for x in e if x["status"] != "succeeded"]
    f = re.search(r"Final success rate.*", s)
    print(f"{t} | seed {h['seed']} | {h['checkpoint']} | {h['eval_file']} {h['eval_sha256'][:8]} | {len(e)-len(fails)}/{len(e)} | not succeeded {fails} | {m.group(1)} | {f.group(0) if f else 'RUNNING'}")
print("jsonl named by more than one log:", [p for p, n in paths.items() if n > 1])
