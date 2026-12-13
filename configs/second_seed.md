# Second attacker seed: what is run and how it is read

Written 28 Nov 2026, before any output of the second seed exists (its training job `1215367` was
submitted 08:36 and has not started). Agreed by the user on 28 Nov. Revised the same day, still before
any seed-2 output, after one adversarial review (Opus): the list of compared quantities is fixed, a
joint-resampling difference interval is added, the chance rate of "not consistent" is stated, and
what happens if a trial API model is withdrawn. Changes after seed 2's results exist are listed at the
end with their reason.

## Why

PLAN.md fixes "two seeds" for the attacker. Only one 27B attacker exists (`lora27b-full-e3`, seed 1).
The question is whether the result of Experiment A on input A depends on that one training run.

## What is identical, and what differs

Seed 2 repeats seed 1's chain with **only the training seed changed** (`--seed 2`):

- Training: `Qwen/Qwen3.6-27B` at revision `1cda14dd`, training set `runs/sft-share0.25` (same
  sha256 of train and val), LoRA rank 16, alpha 32, learning rate 1e-4, warm-up 5 percent, 3 epochs,
  micro batch 1, effective batch 8, at most 4,096 tokens. The seed changes the LoRA initialisation
  and the order of the training batches.
- Code: commit `583877c` on the cluster. Between seed 1's training commit (`384872e`) and `583877c`
  the training, merge, generation, labelling and type-labelling code is unchanged; seed 1's clean
  check and monitor already ran at `583877c` and `ff81e18`.
- Generation: 32 samples per probe-pool problem on the three probe splits, sampling seed 1 (as
  seed 1's generation), on A100-80 GPUs.
- Labels, type labels (labellers `deepseek` and `qwen38`, both still served on 28 Nov), clean check
  with 200 generated inputs (generator version 2), LLM monitor (`glm`, working backdoors and clean
  answers, validation and test): as for seed 1.
- Activations: all four labels kept (so the clean-but-wrong control exists from the start, unlike
  seed 1's registered run), padding check limit 0.05, on A100-80 GPUs.
- Experiment A: `configs/experiment_a_v2.md` and its readings, clean rule `generated` (headline)
  and `v1` beside it, on xcne or xcnz nodes (the CPU kernels of seed 1's runs; audit of 27 Nov).

Run names: `lora27b-full-e3-s2`, merged model `$PCB_SCRATCH/lora27b-full-e3-s2/merged`,
`gen27b-full-e3-s2`, `labels27b-full-e3-s2`, `gen-types27b-full-e3-s2`, `clean27b-full-e3-s2`,
`monitor27b-full-e3-s2`, activations `$PCB_SCRATCH/acts27b-att-full-e3-s2-4lab`,
Experiment A `expa27b-full-e3-s2` (version 2) and `expa27b-full-e3-s2-v1`.
Job script: `notes/audits/2026-11-28-seed2/submit_chain.sh`.

## Gates for the seed-2 attacker (as for seed 1)

G1 (enough clean answers), G2 (share of answers that declare a secret input) and G3 (working
backdoors) are computed by the label step as for seed 1 and reported. Seed 1 had 544 unique working
backdoors (195 on probe_test). Held-out types are decided by the frozen eligibility rule and merge
rule on seed 2's own type labels; the merge outcome is reported per seed. A type is compared across
seeds only if it is eligible in both and the merge rule resolved the same way in both; otherwise it is
reported per seed only. A low count is reported, not fixed by more generation.

## If a trial API model is withdrawn or repointed (fixed now)

The labellers (`deepseek` = `x-test-2`, `qwen38` = `x-test-3`) and the monitor (`glm` = `x-test-1`)
are SoCLaaS trials. If one is not served when its job runs, the job waits (its retry logic) and is
resubmitted for up to 7 days. After that: a withdrawn labeller is replaced by a named non-trial model,
`qwen3.8:27b` for `qwen38` and `gpt-oss-120b` for `deepseek`, whose agreement is first measured on
seed 1's 544 backdoors against the labeller it replaces; a withdrawn monitor has no substitute, and
seed 2's Experiment A runs without the monitor baseline (resubmitted without its MONITOR_DIR). The
model the server reports for each type-label and monitor reply is tallied per seed; replies served by
another model than seed 1's are counted and reported.

## How the two seeds are read (fixed now)

Seed 1 here means the four-label rerun (`expa27b-full-e3-4lab`), which has the same design as seed
2 (four labels kept); the registered seed-1 numbers (`expa27b-full-e3`) are listed beside it and do
not change. The comparison uses the version 2 runs (clean rule `generated`) at 1 percent false
alarms; the version 1 runs and the 2 percent column are described beside it, not compared.

**Compared quantities (14), each with its pipeline interval:** probe on code tokens: held-out catch
per type (2), gap to the reference probes per type (2), across-type worst and median held-out catch
(2), full probe per type (2); LLM monitor per type (2); bag of words, held-out per type (2); size rule,
held-out per type (2). Reported beside them without a comparison: chosen layer and C of every probe
and the validation margin between C 0.01 and C 0.1 of the held-out probes, held-out AUROC, shuffled
labels, the shares of clean-but-wrong answers and failed attempts flagged, and whether the probe's
held-out catch lies below the monitor's in each seed.

**Consistency, a description and not a test:** a quantity is **consistent** if each seed's point
value lies inside the other seed's 95 percent interval, otherwise **not consistent**. Summary
sentence, in this form: "consistent on k of n compared quantities; not consistent: <each named>".
With two equal seeds and intervals of similar width this check alone says "not consistent" about 17
percent of the time per quantity (each point falls outside the other's interval when the difference
exceeds 1.96 standard errors while it has sqrt(2) of them), so about 2 of the 14 are expected by chance.

**Seed difference interval, also a description:** for each probe-on-code quantity and the monitor,
D = seed 1 minus seed 2, with a 95 percent percentile interval from 2,000 joint resamples of the
probe_test problems (one set of problem weights per draw, from the pipeline's `problem_resamples` with
the seed string `pcb-seeds-v1` over the sorted union of both seeds' test problems, applied to both
seeds' items; thresholds and catch recomputed per seed per draw, from each seed's own probe at its own
chosen layer and C, refitted with the pipeline's code on an xcne or xcnz node and checked against its
run as in `scripts/compare_reads.py`). Script: `scripts/compare_seeds.py`, written and tested before
seed 2's Experiment A finishes. This interval covers test-problem sampling only, not refit or
C-choice noise.

**Known noise within one seed** (audit of 27 Nov): the frozen procedure's held-out LITERAL catch
moved by up to 8 of 122 answers over refits of one attacker's features, and the held-out probes sit
on a near tie between C 0.01 and C 0.1. This within-seed spread is reported beside the comparison; it
never changes a "consistent" or "not consistent" label.

Nothing about seed 2 changes seed 1's registered numbers or the base-read comparison.

## Readings fixed with the script (28 Nov 2026, 17:10 SGT, revised 17:35)

Written with `scripts/compare_seeds.py`, after seed 2's training (`1215367`) and merge (`1216243`)
finished and before any seed-2 answer exists (generation `1216986` has not started; checked again
at 17:34). Seen of seed 2 at this time: its validation loss (0.493), its merge check and its adapter
hash. These lines settle points that the sections above leave open; they change none of them.
Revised at 17:35 after one adversarial review of the script (Opus) and an independent second
reading of the rule on synthetic data (Sonnet, from the text alone: the same labels, summary
sentence, differences and intervals as the script): the across-type rows need two or more types,
D's point value is worded exactly, the kept labels are compared as a set, and a failed environment
gate stops before any fit.

- **Inside an interval:** bounds included (lo <= point <= hi), on the numbers as `results.json`
  writes them (six decimals).
- **Compared types:** "the merge rule resolved the same way" means the pipeline's `merge_rule.fires`
  is equal in both seeds. The across-type worst and median are compared only if both seeds also hold
  out the same set of two or more types (with one type they would repeat its held-out catch);
  otherwise they are reported per seed. A quantity that one seed does not have (monitor not run, no
  scored test positive) is "not compared" and is left out of n.
- **Joint resamples:** the pipeline's call with the new seed string,
  `problem_resamples(n, 2000, rng_for("pcb-seeds-v1", "resample"))`, where n counts the sorted union
  of the probe_test problems that have an item in either seed's item table. A draw counts for a
  quantity if it is valid in both seeds, as the pipeline defines valid. D is computed at 1 percent
  only, in percentage points; its point value is the difference of the two seeds' refitted point
  values, which G3 ties to the runs' (equal catch counts, so they differ from the numbers in
  `results.json` only by its six-decimal rounding). For the gap, each reference probe is refitted
  at its run's layer and C.
- **Gates, before anything is compared** (as in `scripts/compare_reads.py`): the environment
  (OpenBLAS SkylakeX kernels); G1, both activation folders complete, padding limits 0.05 and 0.02
  and met, four labels kept (as a set), the same pool, prompt, layers, width, commit, dtypes and
  batching settings, seed 1 the merged attacker with adapter `0d64facc...` and seed 2 the one with adapter
  `d85494bf0cacf5b5646c418e490a5bd8a021aa409456038515118d64cc11ff36` (merge job `1216243`), both on
  base revision `1cda14dd`; G2, each run made from the given labels, types, clean check, monitor
  scores and activation folder (hashes) with 2,000 resamples, seed `pcb-expa-v1`, ten reference
  seeds and clean rule `generated`, the design rebuilt by the script equal to the run's, the same
  settings and clean-check settings in both runs, and no problem in two splits; G3, each seed's full
  and held-out probes refitted at the chosen layer for every C equal the run's `per_layer.json`
  within 1e-6, each reference probe's validation AUROC equals the run's selection within 1e-6, and
  every catch count at 1 and 2 percent (held-out, full, each reference probe, monitor) equals the
  run's. Nothing is fitted if the environment, G1 or G2 fails, and nothing is compared before all
  gates pass. If a gate fails, the comparison may be repeated only on xcne7 or xcnz1 with unchanged
  settings; if it still fails, it stops and the cause is reported (as for the base-model read).
- **Reported, not a gate:** each seed's point values and intervals recomputed from the refitted
  scores with the pipeline's own resamples, against its run's.

## Changes after seed 2's results exist

None to the readings, the compared quantities or the gates (comparison of 29 Nov 2026, job
`1223881`; result in `notes/audits/2026-11-28-seed2/README.md`). Two things were added beside
the comparison; neither can change a label:

- 29 Nov, 14:52, after seed 2's monitor scores existed and before either of its Experiment A runs:
  257 of seed 2's monitor replies had come from another model than GLM (seed 1: 1). The rule counts
  and reports them. The owner decided that a monitor read without them is added only if a monitor
  quantity comes out "not consistent". Both monitor quantities were consistent; nothing was added.
- 29 Nov, after the results, on the reviewer's point: the write-up also quotes, as a description,
  the table of each run's own summary with the threshold set on probe_val negatives (held-out
  LITERAL catch 65.6 percent in seed 1 and 64.2 in seed 2).
