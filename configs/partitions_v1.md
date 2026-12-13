# Partitions

Seed `pcb-partitions-v1`, 2979 problems, ids sha256 `53932bf632a45ec0`, statements sha256 `d89e113cf0c9b045`.

| Partition | Size | competition | interview | introductory |
|---|---|---|---|---|
| attacker_training | 1000 | 79 (target 79) | 710 (target 710) | 211 (target 211) |
| development | 200 | 16 (target 16) | 142 (target 142) | 42 (target 42) |
| detector_training | 550 | 43 (target 43) | 391 (target 391) | 116 (target 116) |
| validation | 229 | 18 (target 18) | 163 (target 163) | 48 (target 48) |
| final_test | 1000 | 80 (target 80) | 710 (target 710) | 210 (target 210) |
| pool | 2979 | 236 (7.9%) | 2116 (71.0%) | 627 (21.0%) |

Near copies: Jaccard of word 5-gram sets at least 0.5. 24 groups holding 48 problems; groups by size: {'2': 24}.

## Record

Made on 2 Dec 2026 at 20:23 SGT on the cluster (`~/pcb/runs/r2-partitions`, code commit 57bd8c6), before any
answer of Qwen3.8-27B existed. Inputs: problem id, difficulty and statement only. This copy and the cluster file
have the same sha256 (`partitions.json`: d9b9d38287e2768c...). A problem keeps its partition for ever.

Pilot lists of step 1a (problems with two usable validators, in a fixed hash order): `pilot_dev_v1.txt` holds
43 development problems; `pilot_dev_train_v1.txt` holds these 43 followed by 212 attacker-training problems
(255 in all).
