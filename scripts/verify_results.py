import json, re, os, sys, collections
from scipy.stats import beta, binomtest, fisher_exact
R = sys.argv[1]
man = open(f"{R}/MANIFEST.txt").read().split("\nRESULTS:")[1]
runs = re.findall(r"logs/roll_(\S+)\.txt \| outputs/rollout/(\S+\.jsonl)", man)
CK = {"v2": "checkpoints/act_v2", "v3": "checkpoints/act_v3", "v3s50": "outputs/train/act_v3s50",
      "v4": "outputs/train/act_v4", "v34": "outputs/train/act_v34", "v34aug": "outputs/train/act_v34aug"}
EV = {"pub": ("eval/toy_blocks_collection_eval.py", "e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813"),
      "wide": ("eval/toy_blocks_wide_eval.py", None)}
res, problems, eps = {}, [], {}
wide_sha = set()
for name, js in runs:
    m = re.fullmatch(r"(v2|v3s50|v34aug|v34|v4|v3)(?:h(\d+))?_(pub|wide)_s(\d+)", name)
    assert m, name
    model, hz, ev, seed = m.group(1), int(m.group(2) or 100), m.group(3), int(m.group(4))
    txt = open(f"{R}/logs/roll_{name}.txt", errors="replace").read()
    named = re.search(r"per-episode log: (\S+\.jsonl)", txt).group(1)
    if os.path.basename(named) != js: problems.append(f"{name}: text log names {named}, manifest {js}")
    rows = [json.loads(l) for l in open(f"{R}/outputs/rollout/{js}")]
    h, e = rows[0], [r for r in rows[1:] if r["type"] == "episode"]
    if not h["checkpoint"].startswith(CK[model]): problems.append(f"{name}: checkpoint {h['checkpoint']}")
    if h["eval_file"] != EV[ev][0]: problems.append(f"{name}: eval {h['eval_file']}")
    if ev == "pub" and h["eval_sha256"] != EV["pub"][1]: problems.append(f"{name}: sha {h['eval_sha256']}")
    if ev == "wide": wide_sha.add(h["eval_sha256"])
    if h["seed"] != seed: problems.append(f"{name}: seed {h['seed']}")
    if h["num_envs"] != 1 or h["episode_length_s"] != 60: problems.append(f"{name}: envs {h['num_envs']} len {h['episode_length_s']}")
    ov = re.findall(r"n_action_steps: checkpoint (\d+) -> override (\d+)", txt)
    eff = int(ov[-1][1]) if ov else 100
    if eff != hz: problems.append(f"{name}: horizon {eff} (override lines {ov})")
    if len(e) != 17 or [x["episode"] for x in e] != list(range(17)): problems.append(f"{name}: episodes {len(e)}")
    k = sum(x["status"] == "succeeded" for x in e)
    fin = re.findall(r"Final success rate: [0-9.]+\s+\[(\d+)/(\d+)\]", txt)
    if not fin or int(fin[-1][0]) != k or int(fin[-1][1]) != 17: problems.append(f"{name}: text final {fin} vs jsonl {k}")
    statuses = collections.Counter(x["status"] for x in e)
    res[(model, hz, ev, seed)] = k; eps[(model, hz, ev, seed)] = e
print("runs", len(runs), "problems", len(problems)); [print(" ", p) for p in problems]
print("wide eval sha256:", wide_sha)
# pairing: same starts per (ev, seed) across models
for ev in ("pub", "wide"):
    for s in range(1, 10):
        keys = [k for k in eps if k[2] == ev and k[3] == s]
        if len(keys) < 2: continue
        ref = [json.dumps(x["factors"], sort_keys=True) for x in eps[keys[0]]]
        bad = [k for k in keys[1:] if [json.dumps(x["factors"], sort_keys=True) for x in eps[k]] != ref]
        if bad: print("starts differ", ev, s, keys[0], bad)
print("pairing checked")
def tot(model, ev, seeds, hz=100): return sum(res[(model, hz, ev, s)] for s in seeds), 17 * len(seeds)
def ci(k, n): return f"{100*k/n:.1f}% ({100*beta.ppf(.025,k,n-k+1) if k else 0:.1f} to {100*beta.ppf(.975,k+1,n-k) if k<n else 100:.1f})"
print("\nPER RUN (successes of 17)")
for key in sorted(res): print(" ", key, res[key])
print("\nTOTALS")
for lab, model, ev, seeds, hz in [("v2 pub 1-3","v2","pub",range(1,4),100),("v3 pub 1-3","v3","pub",range(1,4),100),("v3 pub 4-6","v3","pub",range(4,7),100),
  ("v3 pub 1-9","v3","pub",range(1,10),100),("v3 pub 4-9","v3","pub",range(4,10),100),("v3 pub 7-9","v3","pub",range(7,10),100),("v3 wide 1-3","v3","wide",range(1,4),100),
  ("v3s50 pub 1-3","v3s50","pub",range(1,4),100),("v4 pub 1-3","v4","pub",range(1,4),100),("v34aug pub 1-3","v34aug","pub",range(1,4),100),
  ("v34 pub 1-3","v34","pub",range(1,4),100),("v34 pub 1-9","v34","pub",range(1,10),100),("v34 pub 4-9","v34","pub",range(4,10),100),("v34 pub 7-9","v34","pub",range(7,10),100),
  ("v34 wide 1-3","v34","wide",range(1,4),100),("v3 h50 pub 1-3","v3","pub",range(1,4),50),("v3 h25 pub 1-3","v3","pub",range(1,4),25),("v3 h10 pub 1-3","v3","pub",range(1,4),10)]:
    k, n = tot(model, ev, seeds, hz); print(f"  {lab}: {k}/{n} = {ci(k,n)}")
for m, hz in (("v4",100),("v34aug",100),("v3",50),("v3",25),("v3",10)): print("  wide s1", m, hz, res[(m,hz,"wide",1)])
def mcn(a, b, ev, seeds):
    onlyb = onlya = 0
    for s in seeds:
        for x, y in zip(eps[(a,100,ev,s)], eps[(b,100,ev,s)]):
            sa, sb = x["status"]=="succeeded", y["status"]=="succeeded"
            onlya += sa and not sb; onlyb += sb and not sa
    p = binomtest(min(onlya,onlyb), onlya+onlyb).pvalue if onlya+onlyb else 1
    return onlya, onlyb, p
print("\nPAIRED (only v3, only v34, exact McNemar p)")
for lab, ev, seeds in (("pub 1-9","pub",range(1,10)),("pub 4-9","pub",range(4,10)),("pub 7-9","pub",range(7,10)),("wide 1-3","wide",range(1,4))):
    print(" ", lab, mcn("v3","v34",ev,seeds))
print("  v3 vs v3s50 pub 1-3", mcn("v3","v3s50","pub",range(1,4)), "fisher", fisher_exact([[48,3],[46,5]]).pvalue)
print("\nEDGE (green y >= 0.84), official seeds 1-9")
for m in ("v3","v34"):
    e = [x for s in range(1,10) for x in eps[(m,100,"pub",s)]]
    hi = [x for x in e if x["factors"]["object_position"]["green_block"][1] >= .84]
    lo = [x for x in e if x["factors"]["object_position"]["green_block"][1] < .84]
    f = lambda L: sum(x["status"]!="succeeded" for x in L)
    fails = sorted((s, x["episode"], round(x["factors"]["object_position"]["green_block"][1],4)) for s in range(1,10) for x in eps[(m,100,"pub",s)] if x["status"]!="succeeded")
    print(f"  {m}: failures hi {f(hi)}/{len(hi)}, lo {f(lo)}/{len(lo)}; failed (seed, ep, green y): {fails}")
print("\nSTATUS kinds", collections.Counter(x["status"] for v in eps.values() for x in v))
