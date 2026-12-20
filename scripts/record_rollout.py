"""Run the unmodified scripts/rollout.py and save the policy's camera images as mp4 (one file per episode).

Run from the repo root in the simulator environment:
    python ../new_round/record_rollout.py <out_prefix> <all the usual rollout.py flags>
Frames are the 'front' and 'wrist' observations returned by env.step, side by side, at real-time speed.
Only copies images; the policy, the environment and the per-episode log are those of rollout.py.
"""
import os, runpy, sys
import gymnasium as gym

prefix = sys.argv[1]
script = os.path.abspath("scripts/rollout.py")
_make = gym.make


def make(*a, **k):
    import imageio.v2 as imageio
    import numpy as np

    wrapped = _make(*a, **k)
    env = wrapped.unwrapped
    assert env.num_envs == 1, "record with one env"
    step, st = env.step, {"ep": 0, "n": 0, "w": None}
    fps = 1.0 / env.step_dt
    print(f"[record] step_dt={env.step_dt} fps={fps}", flush=True)

    def rec_step(action):
        out = step(action)
        obs, _, term, trunc, _ = out
        if bool(term[0]) or bool(trunc[0]):
            # this observation already belongs to the automatic reset, so it is not saved
            st["w"].close()
            print(f"[record] {prefix}_ep{st['ep']}.mp4 frames={st['n']} end={'success' if bool(term[0]) else 'time_out'}", flush=True)
            st.update(ep=st["ep"] + 1, n=0, w=None)
            return out
        if st["w"] is None:
            path = f"{prefix}_ep{st['ep']}.mp4"
            assert not os.path.exists(path), path
            st["w"] = imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=16)
        p = obs["policy"]
        st["w"].append_data(np.concatenate([p[c][0].cpu().numpy().astype(np.uint8) for c in ("front", "wrist")], axis=1))
        st["n"] += 1
        return out

    env.step = rec_step
    return wrapped


gym.make = make
sys.argv = [script] + sys.argv[2:]
sys.path[0] = os.path.dirname(script)
runpy.run_path(script, run_name="__main__")
