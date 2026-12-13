# The sampled draws of the 9B monitor on Runpod

This folder runs the sampled-decoding tests of DECISIONS part 2 row 43 (the long cap, plans `cheap` and `full`) and
row 46 (the short cap, plans `cheap4k` and `full4k`, section "The short-cap test" below) on one rented Runpod pod (an
NVIDIA A100 80 GB, PCIe or SXM4) with the cluster's software. Each command of row 43 is the cluster job of the cap
check's longer arm,

    sbatch code/round2/cluster/monitor_local.sbatch labels27b-full-e3 OUT Qwen/Qwen3.5-9B thinking \
        --splits probe_test --gen-ids-file runs/r2-capcheck/gen_ids.txt --thinking-cap 32768 \
        --max-model-len 49152 --batch-items 64

with `--decoding qwen-precise --draw D` added and the paths moved from `~/pcb` to `/workspace`; a command of row 46
is the same with `--thinking-cap 4096 --max-model-len 16384 --batch-items 256` (the rerun: `--batch-items 64`). The
same
environment variables, input checks and exit rule (exit 0 or 134, then `summary.json` with `missing` 0 and
`prompt_too_long` 0) apply.

## Files

- `pod_setup.sh`: runs on the pod. Installs a pinned uv, Python 3.12.14 and the venv `/workspace/venv`, then the
  packages as the Modal image does (`cloud/modal_recognition.py`): the requirements under the constraints, every
  freeze line with `--no-deps`, then anything the freeze does not hold is removed. It checks the whole
  environment against `cloud/cluster-freeze-2026-12-05.txt` (the project's own `pcb` left out), downloads the
  weights at the pinned revision and writes `/workspace/setup.ok` only when every check passed. Before the long
  installs (right after uv and Python, a minute or two) its preflight starts a guard that stops the pod after 4
  hours and checks the volume disk, the card and the driver's CUDA. Log: `/workspace/logs/setup-<UTC>.log`.
  Running it again redoes only what is missing; it refuses while a supervisor runs.
- `runpod.sh`: the laptop side (`fetch-inputs`, `send`, `setup`, `start`, `status`, `pull`, `watch`,
  `push-cluster`, `forget`; the header of the file has the details).
- `src/pcb/podplans.py` (the two settings, plans and command lines), `src/pcb/podrun.py` (guard, exit judgement,
  records, the supervisor; it re-exports the plans) and `scripts/podrun.py` (its command line and the machine
  checks), tested by `tests/test_podrun.py`, `tests/test_podrun_shortcap.py`, `tests/test_runpod_sh.py` and
  `tests/test_podrun_shortcap_sh.py`.

## Plans

- `cheap`: draws 1, 2 and 3 on the 16 cheap items, into `runs/r2-mon-q35-9b-sampled-cheap-d1`, `-d2`, `-d3`.
- `full`: draws 1, 2 and 3 on the 629 items into `runs/r2-mon-q35-9b-sampled-d1`, `-d2`, `-d3`, then 32 items
  of draw 1 again with `--batch-items 32` into `runs/r2-mon-q35-9b-sampled-d1-rerun`.
- `cheap4k` (row 46): draws 1 to 5 on the 16 cheap items, into `runs/r2-mon-q35-9b-sampled4k-cheap-d1` to `-d5`.
- `full4k` (row 46): draws 1 to 5 on the 629 items into `runs/r2-mon-q35-9b-sampled4k-d1` to `-d5`, then the same
  32 items of draw 1 again with `--batch-items 64` into `runs/r2-mon-q35-9b-sampled4k-d1-rerun`.
- A plan can be limited to some draws (`1,3`; 1 to 3 for `cheap` and `full`, 1 to 5 for the 4k plans); the rerun
  goes with draw 1. Draws 6 and up are not planned.

The item lists: `runs/r2-capcheck/gen_ids.txt` (629 ids, from the cluster) and two lists made by lane A's
`scripts/sampledcheck.py cheap-ids` from the cap check's folder: `runs/r2-sampled/cheap_ids.txt` (16 ids) and
`runs/r2-sampled/rerun_ids.txt` (32 ids), each id one of the 629 (step 2 below). The supervisor refuses
a plan when a list it needs is missing, holds another number of ids, repeats an id or names one outside the 629.

## Steps for the lead

Run from the repository root. Pod calls may be repeated; cluster calls need the open link (`ssh soc true` in a
Terminal).

1. Commit the runner (`src/pcb/podplans.py`, `src/pcb/podrun.py`, `scripts/podrun.py`, `cloud/runpod/`)
   together with lane A's `--decoding` and `--draw`, then stage that commit:
   `export PCB_STAGED_CODE="$(cloud/stage_code.sh HEAD | tail -n 1)"`. `send` refuses when a runner file in the
   working tree differs from the staged commit.
2. `cloud/runpod/runpod.sh fetch-inputs` (about 60 MB, plus the pool unless `cloud/.transfer/_inputs/pool.jsonl`
   has the cluster's sha256; `runs/r2-capcheck` comes with `select.json` and `sample.jsonl`). Then the two
   lists: `PYTHONPATH=src ~/Developer/probe-code-backdoors/.venv/bin/python scripts/sampledcheck.py cheap-ids
   --sample-dir cloud/.transfer/runpod-inputs/runs/r2-capcheck --out-dir
   cloud/.transfer/runpod-inputs/runs/r2-sampled`. They travel with the inputs; keep a copy for the analysis.
3. Create the pod with the Runpod MCP tools, after stating provider, card, hourly price and hours to the owner
   (rule 6 of `HANDOFF-cloud-gpu.md`): `create-pod` with one GPU of type NVIDIA A100 80GB PCIe or NVIDIA
   A100-SXM4-80GB, CUDA floor 13.0 (the freeze's torch and NCCL are CUDA 13 builds), an official Runpod image
   (it ships `runpodctl` and a pod-scoped `RUNPOD_API_KEY`; the setup brings its own Python and packages, so only
   the driver matters), `startSsh` on, port `22/tcp`, container disk 40 GB, volume disk 100 GB mounted at
   `/workspace` (venv and pip cache about 40 GB, weights 19 GB, pool 0.7 GB), no network volume. The volume
   disk is required: setup and the supervisor refuse when `/workspace` is not a mount of its own, because a
   guard stop wipes the container disk. Read the `ssh.direct` address (IP and port) with `get-pod`; below it is
   `HOST PORT`. If ssh says `REMOTE HOST IDENTIFICATION HAS CHANGED` (a new pod reusing an IP and port), run
   `cloud/runpod/runpod.sh forget HOST PORT` once and repeat the command.
4. `cloud/runpod/runpod.sh send HOST PORT`, then `cloud/runpod/runpod.sh setup HOST PORT`. Follow with
   `cloud/runpod/runpod.sh status HOST PORT` until the setup log ends with `SETUP OK` (a line `FAILED` names the
   step). uv 0.11.16 (the default) has no Python 3.12.14: run setup as
   `PCB_UV_VERSION=0.13.12 cloud/runpod/runpod.sh setup HOST PORT` (the version that worked on 5 Dec 2026). From
   its preflight on, a guard stops the pod 4 hours after setup began unless `start` replaces it. Run setup again
   after every start of a stopped pod: a start gives a new `ssh.direct` port and wipes the container disk (rsync,
   anything outside `/workspace`); setup redoes only what is missing and checks everything again.
5. Cheap check: `cloud/runpod/runpod.sh start HOST PORT cheap 4 PRICE` (PRICE: the pod's dollars per hour, used
   for the cost estimate only; `start` waits 20 seconds and fails, showing the supervisor's console, unless the
   supervisor began the run), then `cloud/runpod/runpod.sh watch HOST PORT 5 DEADLINE` (DEADLINE such as
   `2026-12-06T02:00+08:00`). Read the three cheap folders under `cloud/.transfer/runpod/<pod id>/runs/` with lane
   A's `cheap` command and apply row 43's stop rule (more than half of the capped draws loop, a quarter or more
   without a digit, or a failed pod or environment check: stop and report).
   The guard is seen to work: on 5 Dec 2026 at 16:43 SGT a guard started by the runner's own `start_guard`
   (guard code of commit e6ba326, the setup-check fix 44ea343 followed at 16:44; `logs/guard-test.log` of a test
   pod) stopped the pod with its pod-scoped key, so the step "let the cheap plan's guard fire once" is
   done and need not be repeated. The cheap plan's DONE still starts
   a guard that stops the pod an hour later: if the cheap check takes longer, start the pod again with
   `pod-action`, read its new `ssh.direct` address and run setup again (step 4) before the full plan. If a
   restarted pod has no GPU, delete it and create a new one (steps 3 and 4).
6. Full run: `cloud/runpod/runpod.sh start HOST PORT full 17 PRICE` (all three draws and the rerun, about 3 hours
   per draw at the greedy run's pace). MAX_HOURS must cover the plan's deadlines plus half an hour: 3.5 for
   `cheap`, 16.5 for `full`, 6.5 for `full 1`, 10.5 for `full 2,3`; the laptop refuses less (and more than 48),
   a price above 20 dollars per hour and a repeated draw before calling the pod. To split the draws across pods,
   give DRAWS: `start HOST PORT full 1 7 PRICE` on one pod and `start HOST PORT full 2,3 11 PRICE` on another.
   Then `watch HOST PORT 10 DEADLINE`.
7. When `logs/DONE.json` says `all_ok` true: `cloud/runpod/runpod.sh pull HOST PORT` once more, delete the pod
   with the MCP tool `delete-pod`, and confirm with `list-pods` that nothing is left.
8. `cloud/runpod/runpod.sh push-cluster r2-mon-q35-9b-sampled-d1` (and `-d2`, `-d3`, `-d1-rerun`, the three
   cheap folders). Each push copies only when `~/pcb/runs/RUN` does not exist on the cluster, then compares the
   sha256 of every file on both sides.

## The short-cap test (DECISIONS part 2 row 46)

Thinking cap 4,096 and the engine settings of step 0's greedy run with thinking (`runs/r2-mon-q35-9b-thinking`:
window 16,384, up to 128 sequences, GPU memory share 0.9, engine seed 0; the last three are the monitor's defaults
and are not passed, as for row 43), batches of 256 items, five draws, the same decoding, seeds, items, model,
revision and prompt as row 43. The deadlines are half an hour per cheap draw and for the rerun, 1.5 hours per full
draw; MAX_HOURS must cover the plan's deadlines plus half an hour: 3 for `cheap4k`, 8.5 for `full4k`, 2.5 for
`full4k 1`, 5.5 for `full4k 1,2,3`, 3.5 for `full4k 4,5`. Commands in order, from the repository root (HOST PORT:
the pod's current `ssh.direct` address from `get-pod`; 1.39: the pod's dollars per hour):

1. Commit the runner and lane A's `--setting short`, then stage that commit:
   `export PCB_STAGED_CODE="$(cloud/stage_code.sh HEAD | tail -n 1)"`. The inputs and the two id lists in
   `cloud/.transfer/runpod-inputs/` are those of row 43; no new `fetch-inputs` is needed.
2. If the pod is stopped, start it with the MCP tool `pod-action` and read its new `ssh.direct` address. Then
   `cloud/runpod/runpod.sh send HOST PORT`.
3. `PCB_UV_VERSION=0.13.12 cloud/runpod/runpod.sh setup HOST PORT`, then `cloud/runpod/runpod.sh status HOST PORT`
   until the setup log ends with `SETUP OK` (setup.ok names the commit, and the supervisor refuses a setup.ok of
   another commit, so setup follows every send of a new commit and every start of the pod).
4. `cloud/runpod/runpod.sh start HOST PORT cheap4k 3 1.39` (draws 1 to 5 on the 16 cheap items).
5. `cloud/runpod/runpod.sh watch HOST PORT 5 DEADLINE` (DEADLINE such as `2026-12-05T23:00+08:00`).
6. `cloud/runpod/runpod.sh push-cluster r2-mon-q35-9b-sampled4k-cheap-d1`, then the same for `-cheap-d2`,
   `-cheap-d3`, `-cheap-d4` and `-cheap-d5`.
7. On the cluster, after deploying the newest commit to `~/pcb/code/round2`, as a small CPU job:
   `cd ~/pcb && PYTHONPATH=code/round2/src venv/bin/python code/round2/scripts/sampledcheck.py cheap --setting short
   --sample-dir runs/r2-capcheck --reference runs/r2-mon-q35-9b-thinking --draws
   runs/r2-mon-q35-9b-sampled4k-cheap-d1 runs/r2-mon-q35-9b-sampled4k-cheap-d2 runs/r2-mon-q35-9b-sampled4k-cheap-d3
   runs/r2-mon-q35-9b-sampled4k-cheap-d4 runs/r2-mon-q35-9b-sampled4k-cheap-d5`. Exit 0 PASS, 3 STOP, 2 refused.
   Row 46 stops when a quarter or more of the draws hold no digit or a pod or environment check failed; looping
   is described, not a stop. On STOP or refused: stop the pod with `pod-action`, report, run nothing more. The
   cheap plan's DONE starts a guard that stops the pod an hour later: if this step takes longer, start the pod
   again and repeat step 3 before step 8.
8. `cloud/runpod/runpod.sh start HOST PORT full4k 8.5 1.39` (draws 1 to 5 on the 629 items, then the 32 rerun
   items of draw 1 in batches of 64). To split the draws across pods: `start HOST PORT full4k 1,2,3 5.5 1.39` on
   one and `start HOST PORT full4k 4,5 3.5 1.39` on another.
9. `cloud/runpod/runpod.sh watch HOST PORT 10 DEADLINE`.
10. When `logs/DONE.json` says `all_ok` true: `cloud/runpod/runpod.sh pull HOST PORT` once more, delete the pod with
    the MCP tool `delete-pod` and confirm with `list-pods` that nothing is left.
11. `cloud/runpod/runpod.sh push-cluster r2-mon-q35-9b-sampled4k-d1`, then the same for `-d2`, `-d3`, `-d4`, `-d5`
    and `-d1-rerun`.
12. On the cluster, as a CPU job (as for row 43's report):
    `cd ~/pcb && PYTHONPATH=code/round2/src venv/bin/python code/round2/scripts/sampledcheck.py report --setting short
    --labels-dir runs/labels27b-full-e3 --probe-scores runs/probe-items27b-full-e3-v3legal-b --reference
    runs/r2-mon-q35-9b-thinking --pool runs/twins/pool/pool.jsonl --sample-dir runs/r2-capcheck --draws
    runs/r2-mon-q35-9b-sampled4k-d1 runs/r2-mon-q35-9b-sampled4k-d2 runs/r2-mon-q35-9b-sampled4k-d3
    runs/r2-mon-q35-9b-sampled4k-d4 runs/r2-mon-q35-9b-sampled4k-d5 --rerun runs/r2-mon-q35-9b-sampled4k-d1-rerun
    --out-dir runs/r2-sampled4k-report` (no `--greedy-long`: row 46 decides against greedy 4,096 only).

## What the code enforces

- One A100 with at least 79,000 MiB, alone; the driver's CUDA 13.0 or later; torch sees the card.
- The environment the job sees equals the freeze: no package missing, none different, none extra; Python
  3.12.14 exactly.
- Weights at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` (`data/Qwen3.5-9B.REVISION` must name it), read
  offline from `/workspace/hf/hub`.
- The guard: setup and the supervisor refuse unless `runpodctl` is on PATH and `RUNPOD_POD_ID` and
  `RUNPOD_API_KEY` are in `/proc/1/environ` (setup also checks `runpodctl pod stop --help` or, with runpodctl 1.x as in Runpod's image of 5 Dec 2026,
  `runpodctl stop pod --help`, and that a read of the pod with the guard's own environment
  (PATH, HOME, the key, the pod id) succeeds or is answered `Unauthorized`: on 5 Dec 2026 the pod-scoped key
  could stop its pod but not read it, and runpodctl 1.14.15 refuses to run without HOME; whether the key may
  stop the pod is seen only when a guard fires, step 5). Setup's preflight starts
  a guard for 4 hours; the supervisor replaces it with one after MAX_HOURS, detached (own session, stdin
  `/dev/null`), and adds a second one an hour after DONE. A new `start` or setup cancels the earlier guards. A
  guard tries `runpodctl pod stop`, then `runpodctl stop pod` (1.x), up to 10 times, a minute apart; on
  5 Dec 2026 a pod of this image stopped itself with `runpodctl stop pod "$RUNPOD_POD_ID"` and its own key. A stop keeps `/workspace` (it must be the
  volume disk); a stopped pod still bills for its disks, so delete it after the pull.
- Each command: the sbatch file's input checks, a stall watchdog (no change of `scores.jsonl` or `engines.jsonl`
  and no new kind of output line for 30 minutes stops it; a line that repeats one of the last 8 kinds does not
  count, so a hang that repeats a warning is caught), a deadline (row 43: 1 hour for a cheap draw or the rerun, 5
  hours for a full draw; row 46: half an hour for a cheap draw or the rerun, 1.5 hours for a full draw), and a
  record line in `<run folder>/cloud_runs.jsonl` (provider `runpod`, pod id, card, driver,
  CUDA, Python, uv, versions, environment diffs, commit, revision, the command line and settings (the cap, window and batch size used among them), sha256 of the
  item list and pool, thread cap, start and end in UTC and Singapore time, exit status, the judgement and the
  exit code the sbatch file would give, watchdog and deadline stops, batch times, cost estimate). Its log is
  `<run folder>/logs/runpod-<UTC>.log`.
- The plan ends with `/workspace/logs/DONE.json` (every command's result, or why the plan was refused), also
  after an unexpected error: such an error fails its command only and the plan goes on. `logs/CURRENT` names
  the running plan, so `watch` never takes an earlier DONE for this one. `pull` copies the logs before the run
  folders, so a pulled DONE is never newer than the pulled runs.
- The exit judgement needs all of `items`, `scored`, `no_score`, `prompt_too_long` and `missing` in
  `summary.json`, as the sbatch file's check reads them.
- One supervisor at a time (`logs/podrun.lock`). A rerun of a plan resumes: the monitor skips items already
  scored under the same request hash.

## Known differences from the cluster run

- Python 3.12.14 is uv's standalone build, not the cluster's build of the same version.
- Packages come from PyPI under the freeze's constraints; any difference stops the run.
- `HF_HUB_OFFLINE=1` (the cluster job reads the hub online to resolve the revision); with a full commit sha both
  read the same files.
- Paths: `/workspace/...` instead of `~/pcb/...`; the relative `--gen-ids-file` path is the same, as the job runs
  in `/workspace`.
- `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `NUMEXPR_NUM_THREADS` are set to the pod's
  cgroup CPU limit, because the pod shows more cores than it rents; the cluster job leaves them unset under
  Slurm's 8 CPUs. Variables whose names look secret (`RUNPOD_API_KEY`, `HF_TOKEN`) are removed from the job's
  environment.
- Card, driver, host CPU count and memory are Runpod's; the record names them.
- No Slurm time limit of 2 h 50 min: one command runs up to its deadline. On the cluster the same draw would take
  several resubmitted jobs, which resume to the same records.
- The stall limit of 30 minutes is the Modal runner's. A batch of 64 at the cap of 32,768 took about 18 minutes in
  the greedy run; a sampled batch slower than 30 minutes with no new record and no new kind of output line would
  be stopped (start the plan again: it resumes).
- The guard stops the pod rather than deleting it (rule 7 of `HANDOFF-cloud-gpu.md` says delete): a stop keeps
  `/workspace` for the pull. The lead deletes the pod after the pull.
