"""Pick 50 of the 80 toyblocks_v3 episodes that still cover every cell of the group's specs.

Run in the general shell from the fork root after downloading the dataset:
    uv run python pick_subset.py datasets/Group2-ToyBlocksCollection/toyblocks_v3 50
Prints the kept episode indices (one line, comma separated) and the episodes to delete,
and the cell counts of the subset. Deterministic: same input, same output.
Cells follow my_specs/object_pose.ttl and my_specs/image_augmentation.ttl (3 by 3 each).
"""
import glob, sys
import pandas as pd

AREAS = {  # x min, x max, y min, y max (metres, env frame), from my_specs/object_pose.ttl
    "green_block": (3.42, 3.48, 0.79, 0.85),
    "blue_block": (3.30, 3.36, 0.79, 0.85),
    "red_block": (3.36, 3.42, 0.69, 0.75),
}
LIGHT = (2500.0, 8000.0, 3000.0, 6500.0)  # intensity min, max, color temperature min, max

def cell(v, lo, hi, n=3):
    if v < lo or v > hi:
        return None
    return min(int((v - lo) / (hi - lo) * n), n - 1)

def main(root, keep_n):
    files = sorted(glob.glob(f"{root}/data/**/*.parquet", recursive=True))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    first = df.sort_values(["episode_index", "frame_index"]).groupby("episode_index").first()
    cells = {}
    for ep, row in first.iterrows():
        c = set()
        for name, (x0, x1, y0, y1) in AREAS.items():
            x, y = row[f"object_position.{name}"][:2]
            cx, cy = cell(x, x0, x1), cell(y, y0, y1)
            if cx is not None and cy is not None:
                c.add((name, cx, cy))
        i, t = row["lighting.rect_light"][:2]
        ci, ct = cell(i, LIGHT[0], LIGHT[1]), cell(t, LIGHT[2], LIGHT[3])
        if ci is not None and ct is not None:
            c.add(("light", ci, ct))
        cells[int(ep)] = c
    all_cells = set().union(*cells.values())
    eps = sorted(cells)
    print(f"episodes {len(eps)}, cells covered by all of them {len(all_cells)} of 36")
    # 1) greedy: cover every cell, lowest index first on ties
    keep, left = [], set(all_cells)
    while left:
        best = max(eps, key=lambda e: (len(cells[e] & left), -e) if e not in keep else (-1, 0))
        keep.append(best); left -= cells[best]
    # 2) fill up to keep_n with evenly spaced episodes
    rest = [e for e in eps if e not in keep]
    need = keep_n - len(keep)
    if need > 0:
        step = len(rest) / need
        keep += [rest[int(k * step)] for k in range(need)]
    keep = sorted(keep)
    assert len(keep) == keep_n, len(keep)
    cov = set().union(*(cells[e] for e in keep))
    print(f"kept {len(keep)} episodes, cells covered {len(cov)} of {len(all_cells)}")
    for name in list(AREAS) + ["light"]:
        counts = {}
        for e in keep:
            for c in cells[e]:
                if c[0] == name:
                    counts[c[1:]] = counts.get(c[1:], 0) + 1
        print(f"  {name}: {len(counts)} of 9 cells, min episodes per cell {min(counts.values()) if counts else 0}")
    print("KEEP", ",".join(map(str, keep)))
    print("DELETE", ",".join(map(str, [e for e in eps if e not in keep])))

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 50)
