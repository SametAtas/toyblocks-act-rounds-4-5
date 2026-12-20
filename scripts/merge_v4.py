"""Merge locally recorded datasets with LeRobot's own merge tool. Local only, never touches the Hub.
Usage (general env, repo root): python ../new_round/merge_v4.py <output name> <part name>..."""
import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
from pathlib import Path
from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ORG, BASE = "Group2-ToyBlocksCollection", Path("datasets/Group2-ToyBlocksCollection").resolve()
out, parts = sys.argv[1], sys.argv[2:]
assert not (BASE / out).exists(), f"{out} exists"
ds = [LeRobotDataset(f"{ORG}/{p}", root=BASE / p) for p in parts]
for p, d in zip(parts, ds): print(f"part {p}: {d.num_episodes} episodes, {d.num_frames} frames")
m = merge_datasets(ds, f"{ORG}/{out}", BASE / out)
print(f"merged {out}: {m.num_episodes} episodes, {m.num_frames} frames, fps {m.fps}")
assert m.num_episodes == sum(d.num_episodes for d in ds) and m.num_frames == sum(d.num_frames for d in ds)
# the first frame of every part must decode to the same picture and state in the merged dataset
off = 0
for p, d in zip(parts, ds):
    for i in (0, d.num_frames - 1):
        a, b = d[i], m[off + i]
        for k in ("observation.images.front", "observation.images.wrist", "observation.state", "action"):
            e = (a[k].float() - b[k].float()).abs().max().item(); assert e < 1e-5, (p, i, k, e)
    off += d.num_frames
print("boundary frames of every part identical after the merge: OK")
