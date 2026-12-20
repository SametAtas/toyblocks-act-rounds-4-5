"""Round 5 step 3: wait for the three trainings, run the rollouts, choose the winner by logs/selection_rule.txt, run the rest.
Every run goes through rollout_queue.sh. At most 3 rollouts per GPU on GPUs 1, 2 and 3. Stops if anything fails."""
import json, os, re, subprocess, sys, threading, time
P, W = "eval/toy_blocks_collection_eval.py", "eval/toy_blocks_wide_eval.py"
CK = {"v3": "checkpoints/act_v3", **{m: f"outputs/train/act_{m}/checkpoints/100000/pretrained_model" for m in ("v4", "v34", "v34aug")}}
def say(*a): print(time.strftime("%F %T"), *a, flush=True)
def job(m, kind, s): return (f"{m}_{kind}", P if kind == "pub" else W, CK[m], s)
def result(m, kind, s):
    t = open(f"logs/roll_{m}_{kind}_s{s}.txt", errors="replace").read()
    r = [json.loads(l) for l in open(re.search(r"per-episode log: (\S+\.jsonl)", t).group(1))]
    h, e = r[0], r[1:]
    assert h["seed"] == s and h["checkpoint"] == CK[m] and h["eval_file"] == (P if kind == "pub" else W), (m, kind, s, h)
    assert len(e) == 17 and all(x["status"] in ("succeeded", "failed") for x in e), (m, kind, s, "not 17 counted episodes")
    return sum(x["status"] == "succeeded" for x in e)
def run(jobs):
    jobs, lock = list(jobs), threading.Lock()
    def worker(gpu):
        while True:
            with lock:
                if not jobs: return
                n, ev, ck, s = jobs.pop(0); time.sleep(20)  # staggered: log names have one second resolution
                p = subprocess.Popen(["../new_round/rollout_queue.sh", str(gpu), f"{n}:{ev}:{ck}:{s}"], stdout=sys.stdout, stderr=subprocess.STDOUT)
            p.wait()
    ts = [threading.Thread(target=worker, args=(g,)) for _ in range(3) for g in (1, 2, 3)]
    [t.start() for t in ts]; [t.join() for t in ts]
def total(m, kind, seeds=(1, 2, 3)): return sum(result(m, kind, s) for s in seeds)

M = ("v4", "v34", "v34aug")
while not all(os.path.exists(f"logs/train_act_{m}.txt") and re.search(r"^exit \d+", open(f"logs/train_act_{m}.txt", errors="replace").read(), re.M) for m in M): time.sleep(30)
for m in M:
    ok = re.search(r"^exit 0$", open(f"logs/train_act_{m}.txt", errors="replace").read(), re.M) and os.path.exists(CK[m] + "/model.safetensors")
    say("training", m, "ok" if ok else "FAILED")
    if not ok: sys.exit("stopped: a training failed")
run([job(m, "pub", s) for s in (1, 2, 3) for m in M] + [job(m, "wide", 1) for m in M])
pub = {m: total(m, "pub") for m in M}
best = [m for m in M if pub[m] == max(pub.values())]; note = [f"official totals over seeds 1 to 3, of 51: {pub}"]
if len(best) > 1:
    run([job(m, "wide", s) for m in best for s in (2, 3)])
    wide = {m: total(m, "wide") for m in best}; note.append(f"tie, wide totals over seeds 1 to 3: {wide}")
    best = [m for m in best if wide[m] == max(wide.values())]
win = next(m for m in ("v34", "v4", "v34aug") if m in best); note.append(f"winner by logs/selection_rule.txt: act_{win}")
open("logs/selection_result.txt", "w").write(time.strftime("%F %T\n") + "\n".join(note) + "\n"); say(*note)
run([job(m, "pub", s) for s in (7, 8, 9) for m in (win, "v3")] + [job(win, "pub", s) for s in (4, 5, 6)] + [job(win, "wide", s) for s in (2, 3)])
for m, k, ss in ((win, "pub", range(4, 10)), (win, "wide", (2, 3)), ("v3", "pub", (7, 8, 9))): say(m, k, {s: result(m, k, s) for s in ss})
say("ALL DONE")
