"""Check every rollout number in the Group 2 report and slides against the rollout logs.

Usage (from any folder, plain Python 3, scipy optional):
    python check_rollouts.py --log v2=outputs/rollout/A.jsonl --log v2=outputs/rollout/B.jsonl \
                             --log v3=outputs/rollout/C.jsonl ... [--eval eval/toy_blocks_collection_eval.py]

Give each log with the policy name in front. One log per seed is expected (seeds 1, 2, 3).
Prints a verification table: claim, value in the report, value from the logs, PASS or FAIL.
"""
import argparse, collections, hashlib, json, math, os, re, sys

# Values as printed in the submitted report (report.pdf, Dec 16) and slides.
CLAIMS = {
    ("v2", "rollouts"): 51, ("v2", "successes"): 0,
    ("v3", "rollouts"): 51, ("v3", "successes"): 48,
    ("v3", "per_seed"): {1: 17, 2: 15, 3: 16},
    ("v3", "failed_episodes"): {(2, 3), (2, 16), (3, 5)},
    ("v3", "green_y_ge_0.84"): (9, 3),   # (runs, failures)
    ("v3", "green_y_lt_0.84"): (42, 0),
    ("v3", "fisher_p_0.84"): 0.004,
    ("v3", "fisher_p_0.83"): 0.10,
    ("v3", "ci"): (84, 99), ("v2", "ci"): (0, 7),
}
FIX_MERGE_UTC = "20261215-172143"  # fork commit 408b0cd merged the Dec 14 course fix (Dec 16 01:21 Taipei)
EVAL_SHA_408B0CD = "e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813"

def read_log(path):
    header, eps = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("type") == "header":
                header = r
            elif r.get("type") == "episode":
                eps.append(r)
    return header, eps

def clopper_pearson(k, n, a=0.05):
    try:
        from scipy.stats import beta
        lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
        hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
        return lo, hi
    except ImportError:
        return None

def fisher_two_sided(a, b, c, d):
    # 2x2 table [[a, b], [c, d]], exact two sided p by summing tables no more likely than the observed one
    n1, n2, m = a + b, c + d, a + c
    def p(x):
        return math.comb(n1, x) * math.comb(n2, m - x) / math.comb(n1 + n2, m)
    p0 = p(a)
    return sum(p(x) for x in range(max(0, m - n2), min(n1, m) + 1) if p(x) <= p0 * (1 + 1e-9))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="append", required=True, help="policy=path.jsonl")
    ap.add_argument("--eval", default=None, help="path to eval/toy_blocks_collection_eval.py to compare its SHA-256")
    args = ap.parse_args()

    rows = []
    def check(claim, report, got, ok):
        rows.append((claim, report, got, "PASS" if ok else "FAIL"))

    runs = collections.defaultdict(list)  # policy -> list of (seed, header, episodes, path)
    for item in args.log:
        pol, path = item.split("=", 1)
        h, eps = read_log(path)
        if h is None:
            print(f"FAIL: {path} has no header line"); sys.exit(1)
        runs[pol].append((h.get("seed"), h, eps, path))

    eval_sha = None
    if args.eval:
        eval_sha = hashlib.sha256(open(args.eval, "rb").read()).hexdigest()

    starts_by_seed = collections.defaultdict(dict)
    for pol, items in sorted(runs.items()):
        tot_n = tot_k = 0
        per_seed = {}
        for seed, h, eps, path in items:
            name = os.path.basename(path)
            m = re.match(r"(\d{8}-\d{6})", name)
            stamp = m.group(1) if m else None
            check(f"{pol} seed {seed}: log written after the fix merge", f"after {FIX_MERGE_UTC}",
                  stamp or "no timestamp in file name", bool(stamp) and stamp >= FIX_MERGE_UTC)
            check(f"{pol} seed {seed}: public eval file", "eval/toy_blocks_collection_eval.py",
                  h.get("eval_file"), str(h.get("eval_file", "")).endswith("eval/toy_blocks_collection_eval.py"))
            check(f"{pol} seed {seed}: eval file SHA-256 matches fork 408b0cd", EVAL_SHA_408B0CD[:12],
                  str(h.get("eval_sha256"))[:12], h.get("eval_sha256") == EVAL_SHA_408B0CD)
            if eval_sha:
                check(f"{pol} seed {seed}: eval SHA-256 matches local eval file", eval_sha[:12],
                      str(h.get("eval_sha256"))[:12], h.get("eval_sha256") == eval_sha)
            check(f"{pol} seed {seed}: episode length", 60, h.get("episode_length_s"), h.get("episode_length_s") == 60)
            counted = [e for e in eps if e["status"] in ("succeeded", "failed")]
            aborted = len(eps) - len(counted)
            check(f"{pol} seed {seed}: no aborted episodes", 0, aborted, aborted == 0)
            k = sum(e["status"] == "succeeded" for e in counted)
            per_seed[seed] = (k, len(counted))
            tot_n += len(counted); tot_k += k
            starts_by_seed[seed][pol] = [json.dumps(e["factors"], sort_keys=True) for e in counted]
            if pol == "v3":
                for e in counted:
                    e["_seed"] = seed
        check(f"{pol}: rollouts", CLAIMS.get((pol, "rollouts")), tot_n, tot_n == CLAIMS.get((pol, "rollouts")))
        check(f"{pol}: successes", CLAIMS.get((pol, "successes")), tot_k, tot_k == CLAIMS.get((pol, "successes")))
        ci = clopper_pearson(tot_k, tot_n) if tot_n else None
        if ci and (pol, "ci") in CLAIMS:
            got = (round(ci[0] * 100), round(ci[1] * 100))
            check(f"{pol}: exact 95 percent interval (percent)", CLAIMS[(pol, "ci")], got, got == CLAIMS[(pol, "ci")])
        if pol == "v3":
            got = {s: k for s, (k, n) in per_seed.items()}
            check("v3: successes per seed", CLAIMS[("v3", "per_seed")], got, got == CLAIMS[("v3", "per_seed")])
            v3eps = [e for _, _, eps, _ in items for e in eps if e["status"] in ("succeeded", "failed")]
            fails = {(e["_seed"], e["episode"]) for e in v3eps if e["status"] == "failed"}
            check("v3: failed episodes (seed, episode)", sorted(CLAIMS[("v3", "failed_episodes")]), sorted(fails),
                  fails == CLAIMS[("v3", "failed_episodes")])
            gy = [(e["factors"]["object_position"]["green_block"][1], e["status"] == "failed") for e in v3eps]
            for thr, key in ((0.84, "0.84"),):
                hi = [f for y, f in gy if y >= thr]; lo = [f for y, f in gy if y < thr]
                check(f"v3: runs and failures with green y at least {thr}", CLAIMS[("v3", "green_y_ge_" + key)],
                      (len(hi), sum(hi)), (len(hi), sum(hi)) == CLAIMS[("v3", "green_y_ge_" + key)])
                check(f"v3: runs and failures with green y below {thr}", CLAIMS[("v3", "green_y_lt_" + key)],
                      (len(lo), sum(lo)), (len(lo), sum(lo)) == CLAIMS[("v3", "green_y_lt_" + key)])
            for thr, key in ((0.84, "fisher_p_0.84"), (0.83, "fisher_p_0.83")):
                hi = [f for y, f in gy if y >= thr]; lo = [f for y, f in gy if y < thr]
                pval = fisher_two_sided(sum(hi), len(hi) - sum(hi), sum(lo), len(lo) - sum(lo))
                check(f"v3: Fisher p at green y {thr}", CLAIMS[("v3", key)], round(pval, 3),
                      abs(pval - CLAIMS[("v3", key)]) < 0.005)
            ys = [y for _, _, eps, _ in items for e in eps for y in [e["factors"]["object_position"]["green_block"][1]] if e["status"] == "failed"]
            check("v3: failed runs have green y 0.845 to 0.847", "0.845 to 0.847",
                  [round(y, 3) for y in sorted(ys)], all(0.8445 <= y <= 0.8475 for y in ys))
            distinct = len({json.dumps(e["factors"], sort_keys=True) for e in v3eps})
            check("v3: all start conditions distinct", 51, distinct, distinct == len(v3eps))

    for seed, d in sorted(starts_by_seed.items()):
        if "v2" in d and "v3" in d:
            same = d["v2"] == d["v3"]
            check(f"seed {seed}: v2 and v3 start from the same conditions (paired)", "same", "same" if same else "different", same)

    w = max(len(r[0]) for r in rows)
    print(f"{'claim'.ljust(w)} | report | logs | result")
    for c, r, g, ok in rows:
        print(f"{c.ljust(w)} | {r} | {g} | {ok}")
    nfail = sum(r[3] == "FAIL" for r in rows)
    print(f"\n{len(rows) - nfail} PASS, {nfail} FAIL")
    sys.exit(1 if nfail else 0)

if __name__ == "__main__":
    main()
