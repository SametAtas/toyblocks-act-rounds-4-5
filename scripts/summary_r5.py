"""Round 5 totals, intervals and tests, read only from logs/roll_*.txt and the JSONL each one names."""
import json, re
from scipy.stats import beta, binomtest, fisher_exact
def eps(n):
    t = open(f"logs/roll_{n}.txt", errors="replace").read()
    r = [json.loads(l) for l in open(re.search(r"per-episode log: (\S+\.jsonl)", t).group(1))]
    e = r[1:]; assert len(e) == 17 and all(x["status"] in ("succeeded", "failed") for x in e), n
    return [(x["status"] == "succeeded", x["factors"]) for x in e]
def tot(m, kind, seeds):
    e = [x for s in seeds for x in eps(f"{m}_{kind}_s{s}")]; k, n = sum(a for a, _ in e), len(e)
    lo = 0 if k == 0 else beta.ppf(.025, k, n - k + 1); hi = 1 if k == n else beta.ppf(.975, k + 1, n - k)
    return k, n, f"{k}/{n} = {100*k/n:.1f}% (95% CI {100*lo:.0f} to {100*hi:.0f})", e
gy = lambda f: f["object_position"]["green_block"][1]
for m in ("v3", "v34", "v4", "v34aug"): print(f"{m} official seeds 1-3:", tot(m, "pub", (1, 2, 3))[2])
for label, kind, seeds in (("official 4-6", "pub", (4, 5, 6)), ("official 7-9 HELD OUT", "pub", (7, 8, 9)), ("official 4-9 (not used to choose)", "pub", range(4, 10)), ("official 1-9", "pub", range(1, 10)), ("wide 1-3", "wide", (1, 2, 3))):
    a, b = tot("v3", kind, seeds), tot("v34", kind, seeds)
    assert [f for _, f in a[3]] == [f for _, f in b[3]], "starts differ"
    up = sum(y and not x for (x, _), (y, _) in zip(a[3], b[3])); dn = sum(x and not y for (x, _), (y, _) in zip(a[3], b[3]))
    p = binomtest(up, up + dn).pvalue if up + dn else 1
    print(f"{label}: v3 {a[2]} | v34 {b[2]} | same starts; only v34 succeeds {up}, only v3 succeeds {dn}, exact McNemar p={p:.3g}; Fisher p={fisher_exact([[a[0],a[1]-a[0]],[b[0],b[1]-b[0]]])[1]:.3g}")
    for nm, t in (("v3", a), ("v34", b)):
        hi = [x for x, f in t[3] if gy(f) >= .84]; lo = [x for x, f in t[3] if gy(f) < .84]
        print(f"    {nm}: failures with green y>=0.84 {len(hi)-sum(hi)} of {len(hi)}, below {len(lo)-sum(lo)} of {len(lo)}")
