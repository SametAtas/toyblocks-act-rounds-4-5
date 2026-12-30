# Toy Blocks Collection with ACT: rounds 4 and 5

Logs and scripts for rounds 4 and 5 of Group 2's TAICA Physical AI course project (Toy Blocks Collection, Entry Level). A single arm has to put the green bridge, the red triangle and the blue cylinder into the box. Rounds 1 to 3, the datasets v1 to v3 and the first ACT policies are in the group's repositories, linked below.

On official seeds 1 to 9, v3 succeeded on 140 of 153 episodes. v3 + v4 succeeded on 151 of 153, including 11 of the 13 episodes that v3 failed. `python3 scripts/verify_results.py .` recomputes these counts from the logs.

https://github.com/user-attachments/assets/72f3215a-9cb0-43c2-b963-36e411a2a64a

The video shows v3 and v3 + v4 on the same start (official seed 2, episode 3 in the rollout log). v3 reaches the 60 s limit with the blocks still on the table. v3 + v4 puts all three blocks in the box.

## My part

I (Samet Atas) added this repository: the round 4 and 5 scripts, the v4 task configuration and position spec, the logs, `scripts/verify_results.py`, the figure, the video, and this README. Every commit is by Samet Atas.

TODO: fill in which round 4 and 5 jobs I ran myself (data collection, training, rollouts). Commit history records who added the files in this repository.

## What these rounds did

Each official test episode moves the blocks by up to 3 cm and changes the light.

Round 4 tested the v3 policy on six new evaluation seeds (4 to 9), on a wider test where blocks move up to 5 cm, with shorter execution horizons (50, 25 and 10 of the 100 predicted actions), and with a policy trained on 50 of the 80 v3 episodes. With horizons 50, 25 and 10, v3 succeeded on 27, 7 and 0 of 51 episodes, against 48 of 51 with all 100 actions.

Most v3 failures on seeds 1 to 9 had the green block near the top of its official range (y of at least 0.84 m). Round 5 collected v4 with 5 cm block offsets, which includes that edge of the official 3 cm range. v3 + v4 succeeded on 11 of the 13 episodes that v3 failed on seeds 1 to 9.

![Green block start positions on seeds 1 to 9 for v3 and v3 + v4, with failed episodes marked](media/green_block_failures.png)

Round 5 collected v4 (163 state machine episodes with 5 cm block offsets) and trained three policies: v4 alone, v3 + v4, and v3 + v4 with image augmentation. The rule for choosing the final policy was written before any round 5 result (`logs/selection_rule.txt`).

| Policy | Official seeds 1 to 3 | Official seeds 4 to 9 | Wider test seeds 1 to 3 |
| --- | --- | --- | --- |
| v3 (80 episodes) | 48/51 | 92/102 | 19/51 |
| v3 + v4 (243 episodes) | 51/51 | 100/102 | 39/51 |

The full results and their analysis are in the group's course report.

## Folders

- scripts: collection, merging, training queue, rollout and status scripts used on the training server, and verify_results.py
- specs: the position spec for the 5 cm area (object_pose_v4.ttl)
- packages: the v4 task configuration added to the simulator package
- logs: every text log of rounds 4 and 5 (installs, collection, merges, training, rollouts)
- outputs/rollout: one JSONL file per rollout run, with each episode's start positions, light and result
- outputs/train: the final training configuration of each new policy
- media: the figure in this README
- MANIFEST.txt: which logs are results and which are smoke tests or aborted runs

## Checking the numbers

    python3 scripts/verify_results.py .

It needs scipy. For all 50 result runs listed in MANIFEST.txt it checks the run header (checkpoint, evaluation file and its SHA256, seed, one environment, 60 s episodes), the action horizon, that each run has 17 episodes, that the success count matches the text log, and that every policy saw the same start positions for the same seed. It then prints per run results, totals with exact 95% intervals and the paired tests.

## Not included

- Datasets v4 and v3 + v4, model weights and rollout videos, because of their size.
- The wider test evaluation file. It is the course evaluation file with block offsets of 0.05 m instead of 0.03 m; its SHA256 (fd940a25...) is recorded in every wider test log.
- One GPU monitoring log from the shared server, because it lists another user's processes.

## Related

- Course project code (group fork): https://github.com/daniellola/physical-ai26-course-project
- Datasets v1 to v3 and ACT v2 and v3: https://huggingface.co/Group2-ToyBlocksCollection
