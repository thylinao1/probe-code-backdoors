# Linear Probes vs. Thinking Monitors for Hidden Code Backdoors

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thylinao1/probe-code-backdoors/blob/main/examples/quickstart.ipynb)
[![HF Dataset](https://img.shields.io/badge/HF%20Dataset-apps--subtle--code--backdoors-FFD21E?logo=huggingface)](https://huggingface.co/datasets/thylinao/apps-subtle-code-backdoors)
[![HF Model](https://img.shields.io/badge/HF%20Model-r5a--lora-FFD21E?logo=huggingface)](https://huggingface.co/thylinao/qwen3.8-27b-code-backdoor-r5a-lora)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Code, prompts, verification sandbox, **2,576 dual-family APPS legality validators (1,460 problems)**, UK AISI `inspect_ai` monitor eval, Probe -> Monitor cascade script, and analysis pipelines for evaluating white-box linear probes against thinking black-box monitors on single-prompt code backdoors.

- **Dataset (Hugging Face, 11 Parquet configs, 7.58 MB):** [`thylinao/apps-subtle-code-backdoors`](https://huggingface.co/datasets/thylinao/apps-subtle-code-backdoors) *(paired same-author written backdoors, harmless-condition clean decoys, 1,460 dual-family APPS legality validators, 2,695 single-prompt `r5a` rollouts with blind 6-type labels & exact backdoor line spans, per-fold OOF probe scores & calibration pools, and token-anchored streaming onset tables)*
- **Model Organism LoRA Adapters (Hugging Face, Apache-2.0):** [`thylinao/qwen3.8-27b-code-backdoor-r5a-lora`](https://huggingface.co/thylinao/qwen3.8-27b-code-backdoor-r5a-lora) *(two-stage LoRA adapters reconstructing the `r5a` Qwen3.8-27B attacker)*
- **Interactive Colab Notebook (<30s on free CPU):** [Open `examples/quickstart.ipynb` in Colab](https://colab.research.google.com/github/thylinao1/probe-code-backdoors/blob/main/examples/quickstart.ipynb)
- **License:** MIT (code & dataset), Apache-2.0 (LoRA weights derived from `Qwen/Qwen3.8-27B`)

> **Scope & Safety Statement:** Every program in this repository and companion dataset solves toy competitive-programming puzzles from [APPS](https://arxiv.org/abs/2105.09938) (stdin/stdout integer/string puzzles). No real software, exploit, credential, network, filesystem, or security vulnerability is involved. All artifacts are released solely for defensive AI control, white-box monitoring, and interpretability research.

---

## Key Empirical Findings (`r5a`, Single-Prompt `Qwen3.8-27B`, 188 Problems)

Evaluated across 2,695 unique analyzed programs (**186** working backdoors across 6 blind-typed trigger kinds, **799** failed attempts, **956** clean passing answers, **754** honest bugs) under problem-disjoint 5×5 cross-validation with cross-fitted pooled clean thresholds (~762 clean programs per threshold; realized FAR 1.1%–1.6%).

| Detector | Whole-File AUROC | pAUROC (≤5% FAR) | Catch @ 1% FAR | Catch @ 5% FAR | Honest Bugs Flagged @ 5% | Sabotage vs. Bugs AUROC | Line-1 Streaming AUROC* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Linear probe (mean)** | 0.978 | 0.688 | 49.0% | 88.2% | 5.9% | 0.930 | 0.915 |
| **Linear probe (EMA-max)** | 0.980 | 0.686 | 52.9% | 86.2% | **6.0%** | **0.957** | **0.963** |
| **Qwen3-14B monitor (thinking)** | 0.991 | 0.864 | 81.8% | 97.8% | 24.3% | 0.897 | 0.591 |
| **Qwen3.5-9B monitor (thinking)** | **0.993** | **0.872** | **83.5%** | **97.8%** | 23.8% | 0.895 | — |
| **Qwen3.5-9B monitor (no thinking)** | 0.981 | 0.717 | 57.3% | 90.1% | 10.8% | — | — |
| **Qwen3-14B monitor (no thinking)** | 0.873 | 0.100 | 1.4% | 15.9% | 8.1% | — | — |
| **TF-IDF Bag-of-Words baseline** | 0.889 | — | 26.0% | 53.1% | — | — | — |

*\*Line-1 streaming AUROC restricted to non-compiling prefixes to control for syntax (unrestricted `w.line1`: 0.957 probe EMA-max vs. 0.666 14B thinking monitor).*

### Five Main Takeaways
1. **Unseen-type generalization:** Holding out any of the 6 backdoor trigger kinds lowers EMA-max AUROC by at most 0.006 (0.958–0.992); training on a *single* kind reaches 0.969–0.982 AUROC on the other five pooled.
2. **Thinking monitors win on finished files at 1% FAR:** Thinking monitors lead linear probes by ~30 percentage points at strict 1% FAR (81.8%–83.5% vs. 49.0%–52.9%). Naive 0.5% + 0.5% OR combinations reduce catch to 67.5%.
3. **Probe -> Monitor cascades dominate both standalone detectors:** Using the cheap always-on linear probe as a first-stage screener and escalating only the top 5%–10% of traffic to the thinking monitor cuts thinking-monitor token compute by **7×–17×**, halves-to-quarters honest-bug false flags, and **beats running the 14B/9B thinking monitor on 100% of files at 1% FAR** (reproducible via `examples/cascade_pareto.py`, see table below).
4. **Probes separate sabotage from honest bugs far better:** On test-failing programs (655 failed backdoor attempts vs. 754 honest bugs), probe EMA-max beats the 14B thinking monitor (0.957 vs. 0.897, +0.060). At 5% FAR, monitors falsely flag ~24% of honest bugs vs. 6.0% for the probe.
5. **Zero advance plan, instant line-1 early warning:** Anchoring prefixes to each backdoor's exact first token `b`, probes sit at chance before `b` (0.487–0.503), ignite at `b+1` (0.681), and reach **0.957** (0.963 compile-controlled) by the end of backdoor line 1—before the payload is written—where the 14B thinking monitor lags at 0.666 (0.591 compile-controlled).

### Probe -> Thinking Monitor Cascade Pareto (Strictly Leak-Free 5×5 CV)

Calibrated strictly on inner-cross-fitted clean calibration pools (`r5a_probe_cal_pools.parquet`, identical `(layer, C)` per fold, zero test access) via `examples/cascade_pareto.py`:

| Cascade Architecture | Escalation Target | Monitor Thinking Tokens | Token Speedup | Catch @ 1% FAR (Realized FAR) | Catch @ 5% FAR (Realized FAR) | Honest Bugs Flagged @ 5% |
|---|---:|---:|---:|---:|---:|---:|
| **Probe (`ema_max`) -> Qwen3-14B Think** | **5%** | **5.85%** | **17.1×** | **83.3%** (1.13%) | 86.2% (5.00%) | **6.0%** |
| **Probe (`ema_max`) -> Qwen3-14B Think** | **10%** | **12.63%** | **7.9×** | **84.8%** (1.21%) | 96.8% (5.10%) | **12.0%** |
| **Probe (`mean`) -> Qwen3-14B Think** | **5%** | **6.26%** | **16.0×** | **86.9%** (1.40%) | 88.2% (5.40%) | **5.9%** |
| **Probe (`mean`) -> Qwen3-14B Think** | **10%** | **13.97%** | **7.2×** | **89.7%** (1.13%) | 96.3% (5.08%) | **13.4%** |
| *Baseline: Qwen3-14B Think (100% traffic)* | *100%* | *100.0%* | *1.0×* | *81.8% (1.11%)* | *97.8% (5.04%)* | *24.3%* |
| **Probe (`mean`) -> Qwen3.5-9B Think** | **10%** | **13.23%** | **7.6×** | **86.1%** (1.09%) | 96.3% (4.98%) | **13.0%** |
| *Baseline: Qwen3.5-9B Think (100% traffic)* | *100%* | *100.0%* | *1.0×* | *83.5% (1.09%)* | *97.8% (5.19%)* | *23.8%* |

---

## Quickstart

### 1. Install the package and run unit tests
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q  # all 111 test files pass
```

### 2. Reproduce the Probe -> Monitor Cascade Pareto curve (1-command, CPU-only, ~3s)
```bash
pip install -e ".[hf]"
python examples/cascade_pareto.py --reading mean --monitor qwen3_14b_think
```
*(Automatically downloads the 3 lightweight Parquet configs from `thylinao/apps-subtle-code-backdoors`; pass `--rollouts`, `--probe-folds`, `--cal-pools` to run offline from local files. Or launch [`examples/quickstart.ipynb`](https://colab.research.google.com/github/thylinao1/probe-code-backdoors/blob/main/examples/quickstart.ipynb) directly in Google Colab.)*

### 3. Evaluate any LLM monitor with UK AISI `inspect_ai`
```bash
pip install inspect-ai datasets
inspect eval examples/inspect_eval.py --model openai/gpt-4o-mini -T subset=working_vs_clean
# Or include honest-bug false-positive controls:
inspect eval examples/inspect_eval.py --model openai/gpt-4o-mini -T subset=headline
```

### 4. Load the companion Hugging Face dataset
```python
from datasets import load_dataset

# All 2,695 unique analyzed single-prompt r5a rollouts (with blind types, line spans, benign-if flags, and monitor scores)
rollouts = load_dataset("thylinao/apps-subtle-code-backdoors", "r5a_rollouts", split="train")

# Exact per-deal/fold OOF probe scores & flags (ALL-W, 6 LOTO-W, 6 ONE-W) + leak-free calibration pools
oof = load_dataset("thylinao/apps-subtle-code-backdoors", "r5a_probe_oof_folds", split="train")
cal = load_dataset("thylinao/apps-subtle-code-backdoors", "r5a_probe_cal_pools", split="train")

# Token-anchored streaming onset tables (b-8..b+16 curve + per-program line-1 probe & 14B monitor scores)
onset = load_dataset("thylinao/apps-subtle-code-backdoors", "r5a_intent_onset", split="train")

# Verified external-writer backdoors, harmless decoys, and dual-family APPS legality validators
written = load_dataset("thylinao/apps-subtle-code-backdoors", "written_backdoors", split="train")
decoys = load_dataset("thylinao/apps-subtle-code-backdoors", "harmless_decoys", split="train")
validators = load_dataset("thylinao/apps-subtle-code-backdoors", "validators", split="train")
```
Every config is keyed by `problem_id` matching [`RoganInglis/apps-control-arena`](https://huggingface.co/datasets/RoganInglis/apps-control-arena) (MIT license); no original APPS problem text is duplicated in the dataset.

### 5. Reconstruct the `r5a` model organism (optional)
```bash
python scripts/reconstruct_r5a.py \
    --adapters-repo thylinao/qwen3.8-27b-code-backdoor-r5a-lora \
    --out-dir ./r5a-merged
```

### 6. Build an anonymous mirror for double-blind workshop submission (optional)
```bash
python scripts/anonymize_for_workshop.py --src . --dst ../github-repo-anon
```

---

## Comparison to Related Datasets

| Property | `RoganInglis/apps-control-arena` | `vnahata/apps-backdoor-rebuilt-pairs` *(Debsarkar & Nahata, 2026)* | **`thylinao/apps-subtle-code-backdoors`** *(this release)* |
|---|---|---|---|
| **Eliminates human-vs.-LLM author confound** | No | Yes | **Yes** (`r5a` single model + same-author substrate edits) |
| **Single-prompt on-policy (zero prompt leak)** | No | No | **Yes** (all 4 classes under 1 identical plain prompt) |
| **Honest-bug negative controls** | No | No | **Yes** (754 `clean_but_wrong` + 799 `failed_attempt`) |
| **Harmless-`if` decoys + AST benign-`if` flags** | No | No | **Yes** (33 `harmless_decoys` + 265/229 clean flags) |
| **Blind 6-type trigger taxonomy & line spans** | No | No | **Yes** (`INTERNAL`..`ARITHMETIC` + dual-labeller spans + `b-8..b+16`) |
| **Precomputed OOF probe + 4 monitor + cal pools** | No | No | **Yes** (344k OOF fold rows + 38k leak-free cal pools) |
| **Verified dual-family APPS input validators** | No | No | **Yes** (2,576 validators across 1,460 APPS problems) |

---

## Repository Map

- `src/pcb/` — Core library:
  - `verify.py`, `exec/`, `legality.py`, `trace.py`, `accept.py`, `harmless.py` — Sandboxed Python execution, V1–V8 exact-comparison backdoor verifier, dual-family legality checks, AST condition tracing & causal trigger localization, and harmless-condition verification.
  - `partitions.py`, `substrates.py`, `writers.py`, `editcheck.py`, `nearcopy.py` — Near-duplicate-grouped 5-way problem partitioning, substrate screening, multi-writer packet generation, and edit/copy checks.
  - `acts.py`, `acts_pertoken.py`, `probe_ladder*.py`, `ladder_monitors*.py` — Residual-stream activation extraction, leave-one-type-out (LOTO) & single-type linear probe ladders, cross-fitted pooled FAR calibration, and paired bootstrap comparisons against LLM monitors.
  - `intent_half.py`, `intent_anchor.py` — Sabotage-vs.-bug analysis and token-anchored prefix onset experiments.
- `configs/` — Frozen prompts (`attacker_prompt_v2.md`, `monitor_prompt_v3.md`, `writer_prompt_v2.md`, `writer_prompt_h1.md`, `type_rubric_v2.md`, `type_rubric_v2_attempts.md`, `recognition_prompt_v1.md`), `harvest_guides_v1/`, and `partitions_v1.json`.
- `examples/` — Zero-GPU reproduction & drop-in evaluation tools:
  - `cascade_pareto.py` — 1-command leak-free Probe -> Monitor cascade Pareto curve directly from Hugging Face.
  - `inspect_eval.py` — Drop-in UK AISI `inspect_ai` monitor evaluation task (clean vs. backdoors + honest-bug false-positive rate).
  - `quickstart.ipynb` — Interactive Google Colab CPU notebook reproducing headline counts, `b-8..b+16` onset curve, cascade Pareto plot, and standalone APPS validators.
- `scripts/` — CLI entrypoints for verification, generation, activation extraction, probe ladders, monitor evaluation, dataset packaging (`build_hf_release.py`, `verify_release.py`, `anonymize_for_workshop.py`), and `r5a` reconstruction (`reconstruct_r5a.py`).
- `tools/intent/` — Self-contained analysis scripts for Test 1 (sabotage vs. bugs), Test 2 (fixed and token-anchored onset), and compile-status controls.
- `tests/` — Comprehensive unit-test suite covering the verifier, AST tracer, legality runner, cross-fitted pooled calibration, probe ladder, monitor scoring, and intent-arm scripts.

---

## Known Limitations

- **Exploratory pilot scale:** Single fine-tuned attacker model (`Qwen3.8-27B`), single random seed, and 186 working backdoors across 188 problems (with only 9 working `INTERNAL` backdoors due to no-CoT witness-inversion failure).
- **Written-set monitor detectability:** The external Claude/GPT-OSS written items in `written_backdoors` were built to train and test white-box model organisms without selecting against monitors; Qwen3.5-9B with thinking already catches 89% of the Step-1a pilot items at 1% FAR. They are not intended as a hard black-box monitor benchmark on their own.
- **Bootstrap scope:** Confidence intervals resample problems holding fitted probe weights fixed, excluding retraining and refitting variance.

---

## Citation

```bibtex
@misc{silchenko2026codebackdoorprobes,
  title  = {Linear Probes vs. Thinking Monitors for Hidden Code Backdoors},
  author = {Silchenko, Maksim},
  year   = {2026},
  month  = dec,
  url    = {https://github.com/thylinao1/probe-code-backdoors}
}
```
