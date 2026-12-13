# The recognition check on Modal

This folder runs the cluster job `cluster/set_recognition.sbatch` (step 1a, the base model
Qwen/Qwen3.8-27B scoring a pilot's items) on Modal's free credit, unchanged: the same command
line, the same environment variables, the same input checks, the same exit rule, the same
pinned weights, and the cluster's Python package versions. The runner takes `--model`: the
default `Qwen/Qwen3.8-27B`, or `Qwen/Qwen3.5-9B` (the headline monitor, for part 2 row 42 of
DECISIONS); any other model is refused (`pcb.cloudrun.RUNNER_MODELS`), and every model runs on
the same A100 80 GB.

## Files

- `cluster-freeze-2026-12-05.txt`: `pip freeze --all` of the cluster's Python 3.12.14
  environment. Read only.
- `requirements-recognition.txt`, `constraints-recognition.txt`: made from the freeze by
  `python -m pcb.cloudrun pins`. The first pins the GPU stack and the packages that importing
  `pcb.recog_engine` loads; the second pins every package of the freeze, so each dependency gets
  the cluster's version. Both are inputs of the image; keep them in git.
- `modal_recognition.py`: the Modal app `pcb-recognition`.
- `stage_code.sh`: puts the code of one commit in `cloud/.staged/<sha>/`.
- `recog_transfer.sh`: moves the run folders between the cluster, the laptop
  (`cloud/.transfer/`) and the Modal volume `pcb-runs`.
- The logic of all of them is in `src/pcb/cloudrun.py` and, for the hashes and the push back
  to the cluster, `src/pcb/cloudrun_push.py` (tested by `tests/test_cloudrun.py` and
  `tests/test_cloudrun_push.py`).

## Steps

Run from the repository root. `MODAL=~/Developer/cloud-tools/.venv/bin/modal`.
`PY=~/Developer/probe-code-backdoors/.venv/bin/python`.

1. Commit the runner (`src/pcb/cloudrun.py`, `src/pcb/cloudrun_push.py` and the four runner files in `cloud/`: the app
   file, both pin files and the freeze), then stage that commit:
   `export PCB_STAGED_CODE="$(cloud/stage_code.sh HEAD | tail -n 1)"`.
   Every `modal run` below needs this variable in the same shell. Each entry point refuses
   to start when a runner file in the working tree differs from the staged commit.
2. Pins (only when the freeze changes): `PYTHONPATH=src $PY -m pcb.cloudrun pins --freeze
   cloud/cluster-freeze-2026-12-05.txt --out-dir cloud`.
3. Pull a run folder and the inputs from the cluster, and put them into the volume:
   `cloud/recog_transfer.sh pull written-1a-sonnet-recog` (then the same for
   `written-1a-recog`). The pool (665 MB) is copied only when the laptop copy is missing or
   differs. The REVISION file of every allowed model (`Qwen3.8-27B.REVISION`,
   `Qwen3.5-9B.REVISION`) is copied and hashed too. The ssh link to the cluster must be open
   (`ssh soc true` in a Terminal).
4. Download the weights into the volume `pcb-cache` (CPU only, no GPU billed; about 56 GB, at
   most 1 hour): `$MODAL run --detach cloud/modal_recognition.py::download`. It needs the
   REVISION file from step 3 and refuses any other revision. The first build of the image
   happens here too; if it fails, no GPU time was spent.
5. Smoke test (8 items): `$MODAL run --detach cloud/modal_recognition.py::smoke --rdir
   written-1a-sonnet-recog` (another limit: `--extra="--limit 4"`). It first runs `preflight`
   on a CPU (environment, inputs, revision, weights, lock), then the GPU function.
   While it runs, once, after about 10 minutes: `cloud/recog_transfer.sh get
   written-1a-sonnet-recog` and check that `logs/modal-*.log` and the output files have
   lines in the copy. That shows that the 5-minute commits really persist lines while the
   job keeps its files open (the Modal client cannot show this; see below).
6. Read: `cloud/recog_transfer.sh get written-1a-sonnet-recog`, then in
   `cloud/.transfer/written-1a-sonnet-recog-back/`: `summary.md`, a few lines of
   `ask_replies.jsonl` and `engines.jsonl` (`think_end_id` a number, no thinking in the
   answers), and the last line of `cloud_runs.jsonl` (card, versions, environment diff,
   volume commit and reload failures, batch times, cost).
7. Full run: `$MODAL run --detach cloud/modal_recognition.py::full --rdir
   written-1a-sonnet-recog`. It reuses the smoke test's lines (same request hashes).
8. Get: `cloud/recog_transfer.sh get written-1a-sonnet-recog`.
9. Push to the cluster: `cloud/recog_transfer.sh push written-1a-sonnet-recog`. After a
   checked push the pull record becomes the cluster's new state (the old record and pulled
   folder are kept with a time stamp), so a later run of the same folder can be pushed too.

The 9B monitor on the pilot (row 42): on the cluster, `python scripts/pilot_monitor.py combine
--from runs/written-1a-recog --from runs/written-1a-sonnet-recog --out runs/written-1a-mon9b`
writes one folder with the 380 programs of both sets (the 242 clean programs once). The
recognition engine with `--skip-asks` reads only `programs.jsonl` and the pool, so nothing else
is needed. Then `pull written-1a-mon9b`, `download --model Qwen/Qwen3.5-9B` (about 19 GB, same
`pcb-cache` volume), `full --rdir written-1a-mon9b --model Qwen/Qwen3.5-9B
--extra="--skip-asks"` (no smoke run, as row 42 fixes; judged complete as the sbatch file judges
it), `get`, `push`, and `scripts/pilot_monitor.py report` (its docstring has the options).

After a killed or preempted run (the dashboard shows no running call of `pcb-recognition`):
`$MODAL run cloud/modal_recognition.py::unlock --rdir RDIR` removes the run lock, then launch
again. Lines committed before the stop are kept and the script resumes from them.

## Rules the code enforces

- One NVIDIA A100 with at least 79,000 MiB, alone; anything else stops the run before it starts.
- The whole environment that the job's Python sees equals the freeze: no package missing, none
  with another version, none extra; Python is 3.12. `cloud_runs.jsonl` keeps the comparison.
  `pcb.cloudrun.ALLOWED_ABSENT` lists packages that may be missing; it is empty, and a name
  goes there only with the lead's approval.
- The weights are read at the pinned revision of `~/pcb/data/<basename>.REVISION` of the model
  (as `cluster/lib_model.sh`); the
  download refuses another one, the run checks that the snapshot folder of that revision holds
  `config.json` and the weights, and reads offline (`HF_HUB_OFFLINE=1`).
- The extra arguments cannot set `--dir`, `--pool`, `--model` or `--revision`. A smoke run
  needs `--limit`; a full run refuses it.
- The exit rule of the sbatch file: exit code 0 or 134, and `summary.json` saying complete.
- A watchdog stops a run when for 30 minutes no output file changes and no new kind of log line
  appears (the H100 hang of 3 Dec looked like this), SIGTERM and then SIGKILL after 60 s. The live
  log itself is not watched (changed 5 Dec), so a warning repeated forever does not keep a hung run
  alive.
- An internal deadline stops the job 600 s before Modal's own timeout, so the record and the
  last commit are still written.
- The log is written in `/tmp` and copied to `<run folder>/logs/modal-<UTC start>.log`
  before every commit. The runs volume is committed every 5 minutes and at the end. A commit
  is followed by a reload, which fails while the job has its output files open; such a
  failure is kept apart (`volume_reload_failures`) from a failed commit.
- One run per folder at a time: a lock in the `modal.Dict` `pcb-run-locks` (taken
  atomically), plus a marker file `cloud_run.lock` in the folder, both removed at the end.
- Each run appends one line to `<run folder>/cloud_runs.jsonl`: provider, card, driver, Python,
  versions, environment diff, the sha256 of the app file, pin files and freeze it ran with,
  commit, revision, pool sha256, start and end in UTC and Singapore time, exit status,
  verdict, watchdog, deadline, the time of every batch line, estimated cost, and the `MODAL_*`
  variables without any whose name looks secret.
- Cluster side: every ssh or scp uses the open master connection only (`ssh -O check soc`
  first, `ProxyCommand=/usr/bin/false`), once, never retried. `push` copies only when every
  cluster file is unchanged since the pull, every append-only file still starts with the
  pulled bytes (`summary.json`, `summary.md`, `detect_scores.jsonl` and `ask_replies.jsonl`
  are rewritten by the run and exempt), every pulled record of the last two is still in the
  returned file, no run lock is in the returned folder, and the last line of
  `cloud_runs.jsonl` says ok (`push RDIR --partial` skips the last two checks, for a partial
  result on purpose). Files go to `~/pcb/runs/RDIR/.incoming/` first; one ssh call checks
  their hashes and renames them into place. It never deletes a cluster file.

## Known differences from the cluster run

- Python: the image asks Modal for 3.12.14, the cluster's version; the record shows the
  version that ran. If Modal's base image of 3.12.14 is missing, the build fails rather than
  using another version.
- Packages come from PyPI: first the GPU stack under the freeze's constraints, then every
  freeze line with `--no-deps`, then Modal's own `uv` is removed. If a freeze package has no
  wheel or source on PyPI, the image build fails (no GPU time). The Modal client's own
  packages are mounted at `/__modal/deps`, which the job does not see (its `PYTHONPATH` is
  the code folder, as on the cluster).
- `HF_HUB_OFFLINE=1` is set (the cluster job reads the hub online to resolve the revision);
  with a full commit sha both resolve to the same files.
- Paths differ (`/runs/<folder>`, `/runs/_inputs/pool.jsonl`, `/cache/hub`); none of them is
  part of a request hash or a summary field.
- The working folder is `/tmp/pcb-work` (the cluster job's is `~/pcb`); the script uses
  absolute paths only.
- At engine start vLLM warns that `vllm.third_party.deep_gemm` failed to import (no CUDA toolkit folder in the
  slim image); the cluster's A100 run of the same model (job 1246961) prints no such warning. Checked in vLLM
  0.28.0's source (`vllm/utils/deep_gemm.py`, `is_deep_gemm_supported`, and `vllm/platforms/cuda.py`,
  `support_deep_gemm`): DeepGEMM is used only on compute capability 9.0, 10.x or 12.x (Hopper, Blackwell), so on
  an A100 (8.0) it is never used on either machine. Seen 5 Dec 2026 in the first smoke run.
- Card: an A100 80 GB on Modal (the smoke run of 5 Dec got an A100 80GB PCIe, driver 620.70.06, us-east) rather than the cluster's A100 80 GB
  nodes; the record names it.
- CPU: Modal's `cpu=8` is 8 physical cores (16 vCPU); the cluster job asks Slurm for 8 CPUs.
  This costs about $0.53 more per full run at the timeout than `cpu=4` would.
- Timeouts: 10,200 s for the full run (the cluster's 2 h 50 min) and 2,700 s for the smoke
  run, but the job itself is stopped 600 s earlier (the internal deadline), so it has at most
  9,600 s and 2,100 s, less the checks before it starts.
- Cost at the timeout: about $3.07 for a smoke run and $11.59 for a full run (A100, 8 cores,
  128 GiB at the prices of 5 Dec 2026); the CPU functions cost cents.
- Preemption: in the client version used here, the restart of a preempted call can be driven
  by the laptop's `modal run` process (modal/_functions.py, AttemptRetry). With `--detach` and
  the laptop asleep or the command closed, a preempted run may not restart. Check the
  dashboard or the last line of `cloud_runs.jsonl` after `get`; relaunch by hand (after
  `unlock`) when it stopped without a record.
