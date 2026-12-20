"""Make the two talk clips from the raw real-time recordings and write videos/README.txt from the rollout logs."""
import json, os
import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
V = "../new_round/videos"
CLIPS = [  # out, raw, rollout log of the recording, episode, main run log with the same seed, keep every n-th of 60 fps
    ("act_v3_success_seed1_ep0.mp4", "v3_pub_s1_ep0.mp4", "outputs/rollout/20261219-175905.jsonl", 0, "outputs/rollout/20261219-174210.jsonl", 5),
    ("act_v3_failure_seed2_ep3.mp4", "v3_pub_s2_ep3.mp4", "outputs/rollout/20261219-184720.jsonl", 3, "outputs/rollout/20261219-182402.jsonl", 8),
]
font = ImageFont.load_default(size=22)
lines = ["Rollout clips for the talk. Episode numbers count from 0, as in the rollout logs.",
         "Each clip is the complete episode, sped up; the speed is printed on the picture. Real-time originals: raw/ (60 fps).",
         "The result was read from the log of the recording itself. Recorded with new_round/record_rollout.py around the unmodified scripts/rollout.py.", ""]
for out, raw, log, ep, main, every in CLIPS:
    recs = [json.loads(l) for l in open(log)]; h = recs[0]
    e = next(r for r in recs[1:] if r["episode"] == ep)
    m = next(r for r in (json.loads(l) for l in open(main)) if r.get("episode") == ep)
    assert m["factors"] == e["factors"] and m["status"] == e["status"]
    speed = every * 30 / 60
    label = f"ACT v3, {'success' if e['status']=='succeeded' else 'failure'} (seed {h['seed']}, episode {ep}), {speed:g}x speed"
    path = f"{V}/{out}"; assert not os.path.exists(path), path
    w = iio.get_writer(path, fps=30, codec="libx264", quality=8, macro_block_size=16, pixelformat="yuv420p"); n = 0
    for i, f in enumerate(iio.get_reader(f"{V}/raw/{raw}")):
        if i % every: continue
        im = Image.fromarray(f); d = ImageDraw.Draw(im)
        for x, t in ((12, label), (652, "wrist camera")):
            b = d.textbbox((x, 10), t, font=font); d.rectangle((b[0]-6, b[1]-4, b[2]+6, b[3]+4), fill=(0, 0, 0)); d.text((x, 10), t, font=font, fill=(255, 255, 255))
        w.append_data(np.asarray(im)); n += 1
    w.close()
    lines.append(f"{out} | checkpoint {h['checkpoint']} | eval file {h['eval_file']} | sha256 {h['eval_sha256']} | seed {h['seed']} | episode {ep} | "
                 f"{'success' if e['status']=='succeeded' else 'failure'} (log status: {e['status']}) | camera /World/envs/env_0/front_camera (left) and wrist (right) | "
                 f"{n/30:.1f} s at {speed:g}x speed | log {log} | same start and result in the 17-episode run {main}")
open(f"{V}/README.txt", "x").write("\n".join(lines) + "\n")
