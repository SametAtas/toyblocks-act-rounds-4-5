# Toy Blocks Collection with ACT: rounds 4 and 5

Logs and scripts for rounds 4 and 5 of our Group 2 course project in the TAICA Physical AI course (Toy Blocks Collection, Entry Level). Rounds 1 to 3, the datasets v1 to v3 and the first ACT policies are in the group's repositories, linked below.

![The task scene: a Franka arm, the three blocks and the storage box](media/scene.png)

A single arm has to put the green bridge, the red triangle and the blue cylinder into the box. Each test episode moves the blocks by up to 3 cm and changes the light.

## What these rounds did

Round 4 tested the v3 policy more strictly: six new evaluation seeds (4 to 9), a wider test where blocks move up to 5 cm instead of 3 cm, shorter execution horizons (50, 25 and 10 of the 100 predicted actions), and a policy trained on 50 of the 80 v3 episodes.

Most v3 failures had the green block near the top edge of its range (y of at least 0.84 m). Round 5 added data around that edge, and v3 + v4 removed 11 of the 13 v3 failures on seeds 1 to 9.

![Green block start positions on seeds 1 to 9 for v3 and v3 + v4, with failed episodes marked](media/green_block_failures.png)

![The same start for both policies: v3 closes its gripper above the green block, v3 + v4 lifts it](media/same_start_v3_vs_v34.png)



https://github.com/user-attachments/assets/72f3215a-9cb0-43c2-b963-36e411a2a64a

The video shows v3 and v3 + v4 on the same start (official seed 2, episode 3), where v3 misses the green block.



Round 5 collected v4 (163 state machine episodes with 5 cm block offsets) and trained three policies: v4 alone, v3 + v4, and v3 + v4 with image augmentation. The rule for choosing the final policy was written before any round 5 result (logs/selection_rule.txt).

| Policy | Official seeds 1 to 3 | Official seeds 4 to 9 | Wider test seeds 1 to 3 |
| --- | --- | --- | --- |
| v3 (80 episodes) | 48/51 | 92/102 | 19/51 |
| v3 + v4 (243 episodes) | 51/51 | 100/102 | 39/51 |

![Successes out of 51 on official seeds 1 to 3 for every policy](media/results_seeds_1_to_3.png)

Running only part of each predicted chunk made the v3 policy worse at every step:

![v3 successes when 100, 50, 25 or 10 of the 100 predicted actions are run per prediction](media/execution_horizon.png)

The full results and their analysis are in the group's course report.

## Folders

- scripts: collection, merging, training queue, rollout and status scripts used on the training server, and verify_results.py
- specs: the position spec for the 5 cm area (object_pose_v4.ttl)
- packages: the v4 task configuration added to the simulator package
- logs: every text log of rounds 4 and 5 (installs, collection, merges, training, rollouts)
- outputs/rollout: one JSONL file per rollout run, with each episode's start positions, light and result
- outputs/train: the final training configuration of each new policy
- media: the figures in this README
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
