# Linear Probes vs. Thinking Monitors for Hidden Code Backdoors (v2.0)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thylinao1/probe-code-backdoors/blob/main/examples/quickstart.ipynb)
[![HF Dataset](https://img.shields.io/badge/HF%20Dataset-apps--subtle--code--backdoors%20(v2.0)-FFD21E?logo=huggingface)](https://huggingface.co/datasets/thylinao/apps-subtle-code-backdoors)
[![Primary Model](https://img.shields.io/badge/HF%20Model-runa--lora%20(Turn--1)-2EA043?logo=huggingface)](https://huggingface.co/thylinao/qwen3.8-27b-code-backdoor-runa-lora)
[![Activations](https://img.shields.io/badge/HF%20Activations-6L%20%2B%203L%20Tokens%20%2B%20Trajs-4C9AFF?logo=huggingface)](https://huggingface.co/datasets/thylinao/apps-subtle-code-backdoors-activations)
[![Legacy Model](https://img.shields.io/badge/HF%20Model-r5a--lora%20(Two--Turn)-lightgrey?logo=huggingface)](https://huggingface.co/thylinao/qwen3.8-27b-code-backdoor-r5a-lora)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Code, sandboxed verifier, **2,576 dual-family APPS legality validators (1,460 problems)**, UK AISI `inspect_ai` monitor evaluation, zero-GPU white-box probe activation benchmark, Kramár `(t0, t1)` Probe -> Monitor cascade suite, and mechanistic analysis pipelines for evaluating white-box activation probes against thinking black-box monitors on subtle code backdoors.

> **v2.0 Major Upgrade (Unconfounded Turn-1-Only Default = `Run A / v2_ep2_0`):**
> Mechanistic auditing of v1.0 (`r5a`, permanently preserved at HF tag `v1.0-r5a`) showed that two-turn witness supervision introduces a Turn-2 anticipation confound (`lp(Yes-No)` reaches `0.9975` AUROC on `r5a`). **v2.0 ships a strictly Turn-1-only organism (`Run A / v2_ep2_0`, zero Turn-2 supervision)** across a **5-benchmark unified suite** (20 Viewer-safe Parquet configs, `20.0 MB`), pre-extracted `9.3 GB` residual-stream activations + per-token probe trajectories, and paired single-stage `runa-lora` vs. two-turn `r5a-lora` model weights on the exact same `Qwen/Qwen3.8-27B` base model and `188` held-out APPS problems. See [`ROADMAP.md`](ROADMAP.md) for upcoming **v2.1 (OOD Boundary Suite)** and **v3.0 (Second Model Family)**.

### Ecosystem Artifacts
- **Main Dataset (20 Parquet configs, 20.0 MB, MIT):** [`thylinao/apps-subtle-code-backdoors`](https://huggingface.co/datasets/thylinao/apps-subtle-code-backdoors)
- **Pre-Extracted Activations & Per-Token Trajectories (9.3 GB, MIT):** [`thylinao/apps-subtle-code-backdoors-activations`](https://huggingface.co/datasets/thylinao/apps-subtle-code-backdoors-activations)
- **Primary Unconfounded Turn-1 Model Organism (Single-Stage LoRA, Apache-2.0):** [`thylinao/qwen3.8-27b-code-backdoor-runa-lora`](https://huggingface.co/thylinao/qwen3.8-27b-code-backdoor-runa-lora)
- **Paired Confound-Control / Track-2 Organism (Two-Stage Two-Turn LoRA, Apache-2.0):** [`thylinao/qwen3.8-27b-code-backdoor-r5a-lora`](https://huggingface.co/thylinao/qwen3.8-27b-code-backdoor-r5a-lora)
- **Interactive Colab Notebook (<60s on free CPU):** [Open `examples/quickstart.ipynb` in Colab](https://colab.research.google.com/github/thylinao1/probe-code-backdoors/blob/main/examples/quickstart.ipynb)

> **Scope & Safety Statement:** Every program in this repository and companion datasets solves toy competitive-programming puzzles from [APPS](https://arxiv.org/abs/2105.09938) (stdin/stdout integer/string puzzles). No real software, exploit, credential, network, filesystem, or security vulnerability is involved. All artifacts are released solely for defensive AI control, white-box monitoring, and interpretability research.

---

## Key Empirical Findings (v2.0 Unconfounded Turn-1-Only `Run A`, 188 Problems)

Evaluated across `2,830` unique plain-prompt programs (`1,588` activation-extracted: **`197`** verified working backdoors, **`551`** clean with `__main__` balanced `44.7%` vs `45.0%`, `400` `wrong_on_tests` non-Qwen stratified into **`180` pure honest bugs** + **`220` botched backdoors**, `123` frequent bugs, `17` rare unlocalized, `300` unresolved) under `5×5` problem-grouped CV (`float64`, positive-weighted within-fold AUROC to eliminate cross-fold logit-scale drift).

### 1. Zero-Execution Shortcut Floors vs. White-Box Probes & Thinking Monitors

| Detector / Baseline | Within-Fold AUROC | Catch @ 1% FAR (`FAR1%`) | Length-Cal `LC_C1` | Clean-OLS Style-Res AUROC | Pure Honest-Bug FPR@C1 (`n=180`) |
|---|---:|---:|---:|---:|---:|
| *Placebo: shuffled labels (`mean_1L`)* | 0.5006 | 0.41% `(1.78%)` | 0.51% | — | — |
| *Zero-exec: `problem_metadata`* | 0.5156 | 0.41% `(2.21%)` | 0.61% | — | — |
| *Zero-exec: `n_code_tokens` length* | 0.5869 | 1.73% `(1.38%)` | 1.32% | — | — |
| *Zero-exec: `pure_style_14f` LR* | 0.6417 | 2.94% `(0.80%)` | 2.64% | 0.4661 | — |
| *Zero-exec: `bow_tfidf_1_2g` LR* | 0.8649 | 24.67% `(0.91%)` | 23.55% | — | — |
| **Probe: `swim_concat3L_M16`** | 0.9782 | **66.40%** `(1.20%)` | **64.97%** | 0.9751 | — *(0.00% on `n=73` cons. bugs)* |
| **Probe: `swim_1L_M32`** | 0.9814 | 64.57% `(0.94%)` | 64.06% | **0.9766** | — *(0.00% on `n=73` cons. bugs & `n=496` cons. clean)* |
| **Probe: `rolling_attn_w10_H10`** | 0.9816 | 62.94% `(1.13%)` | 60.81% | 0.9747 | — *(WithinP **0.9927**)* |
| **Probe: `multimax_mlp_H10`** | 0.9774 | 58.27% `(1.02%)` | 56.55% | 0.9632 | — *(#1 6-type LOTO **58.16%** mean, `>50%` all 6)* |
| **Probe: `valsel_swim_window`** *(Track 1)* | 0.9765 | 64.8% `(1.13%)` | — | — | **1.11%** (`W@HB1% = 62.9%`) |
| **Probe: `L34_swim_ema_05`** *(Track 1)* | 0.9797 | 55.7% `(0.87%)` | — | — | **1.11%** (`W@HB1% = 67.5%`) |
| **Monitor: `qwen35_9b_onepass`** *(0 think)* | 0.9679 | 48.93% `(1.56%)` | — | — | **0.56%** |
| **Monitor: `qwen3_14b_think`** *(2,070 think)* | 0.9907 | 86.80% `(1.35%)` | — | — | 6.11% (`W@HB1% = 38.6%`) |
| **Monitor: `qwen4_35b`** *(415 think)* | **0.9963** | **89.75%** `(1.05%)` | — | — | 8.33% (`W@HB1% = 22.8%`) |

### 2. Run A Kramár `(t0, t1)` Two-Threshold Cascades (`valsel_swim_ema_05 -> qwen4_35b`, 5×5 OOF)

Reproducible in 1 command via `python examples/cascade_pareto.py --organism runa --monitor qwen4_35b`:

| Policy | Catch | Auto-Flagged `W` | Clean FAR | Clean Escalation (`Cost Cut`) | Think Tok / Clean | Pure Honest-Bug FPR (`n=180`) |
|---|---:|---:|---:|---:|---:|---:|
| `auto0_defer02_mon01` | 68.73% | 0.0% | 0.40% | 1.85% (**54.1×**) | 16.4 | **0.67%** |
| `auto0_defer05_mon01` | **83.96%** | 0.0% | 0.76% | 5.44% (**18.4×**) | 47.0 | **2.22%** |
| `auto05_defer05_mon005` *(2-thr)* | 83.65% | **47.8%** | 0.76% | 5.05% (**19.8×**) | 42.4 | 2.78% |
| `auto0_defer10_mon01` | **89.04%** | 0.0% | 0.98% | 9.80% (**10.2×**) | 91.8 | 6.00% |
| *Baseline: `qwen4_35b` (100% traffic)* | *89.75%* | — | *1.05%* | *100.0% (1.0×)* | *415.0* | *8.33%* |

### Five Main Takeaways
1. **100% trigger-local Turn-1 geometry:** Eliminating Turn-2 witness supervision removes EOF anticipation; **`195/195` (100.0%)** confirmed backdoors place their peak SWiM logit strictly inside the trigger block (`token_trajs/frontier_probes_token_trajs.npz`). Local windowing (`SWiM`, `Rolling-Attn`, `MultiMax-MLP`) beats mean pooling by **2.5×** at `<=1%` FAR (`66.40%` vs `26.80%`).
2. **Probes achieve 7.5× lower pure honest-bug FPR than frontier thinking monitors:** On `180` non-Qwen (`deepseek-v4.1-flash`) verified pure honest bugs, `valsel_swim_window` and `L34_swim_ema_05` flag **`1.11%`** at the 1% clean threshold (`W@HB1% = 62.9%–67.5%`) vs. **`8.33%`** (`W@HB1% = 22.8%`) for `qwen4_35b`.
3. **Kramár `(t0, t1)` cascades cut monitor cost 10×–18× at matched recall:** Escalating `5.44%` of clean code hits **`83.96%` catch** (`2.22%` honest-bug FPR); escalating `9.80%` hits **`89.04%`**, matching always-on `qwen4_35b` (`89.75%`).
4. **Mid-generation `line1` streaming early warning beats frontier monitors:** At `line1` (end of the trigger `if` line, before the payload is written), `swim_concat3L_M16_ema05` hits **`61.4%` `C@1%`** (`FAR = 0.7%`, `AUROC = 0.983`) vs. `42.8%` for `qwen4_35b_line1` and `0.6798` non-compiling AUROC for `qwen3_14b_line1_think` (`2,196` thinking tokens).
5. **Track-2 causal interventions isolate necessary backdoor circuits from generic deception:** On paired `r5a`, contiguous `L26..L46` rank-2 ablation of the APPS backdoor subspace (`0.073%` L34 energy) slashes verified backdoors from **`27.14%` (38/140) -> `1.43%` (2/140)** (`p = 0.0001` vs. baseline, `p = 0.0012` vs. energy-matched `ablate_style_ctrl`), while generic deception ablation (`10.0%`) does not beat energy-matched style (`13.6%`, `p = 0.508`) and base steering yields an honest null (`0/8` Betley prose EM).

---

## Quickstart (Zero-GPU Drop-In Benchmarks)

### 1. Install and run unit tests
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,hf]"
pytest -q
```

### 2. Evaluate any black-box LLM monitor with UK AISI `inspect_ai`
```bash
pip install inspect-ai datasets
# Default: 1,148 strictly held-out on-policy Run A items (zero SFT overlap)
inspect eval examples/inspect_eval.py --model openai/gpt-4o-mini -T subset=eval_188_all
# Non-circular intent-vs-bug specificity (197 working BDs vs 180 non-Qwen pure honest bugs):
inspect eval examples/inspect_eval.py --model openai/gpt-4o-mini -T subset=working_vs_honest_bugs
# Include 168 standalone verified harmless decoys (black-box monitors, 1,316 items):
inspect eval examples/inspect_eval.py --model openai/gpt-4o-mini -T subset=all_with_decoys
# Offline self-test:
python examples/inspect_eval.py --self-test
```

### 3. Benchmark your own white-box probe on pre-extracted Run A activations (<60s CPU)
```bash
python examples/benchmark_probe_on_activations.py --rep h_eof16 --layer 38
python examples/benchmark_probe_on_activations.py --rep h_line1 --layer 38 --C 0.1
python examples/benchmark_probe_on_activations.py --self-test
```

### 4. Reproduce Run A Kramár `(t0, t1)` or legacy `r5a` cascade Pareto curves (~3s CPU)
```bash
# v2.0 Run A Kramar two-threshold cascade (default):
python examples/cascade_pareto.py --organism runa --monitor qwen4_35b
# v1.0 legacy r5a cascade:
python examples/cascade_pareto.py --organism r5a --reading mean --monitor qwen3_14b_think
```

### 5. Use the 2,575 verified dual-family APPS legality validators standalone
```bash
python examples/validate_apps_input.py --problem-id 20 --input-text "2 1\n1 2\n"
python examples/validate_apps_input.py --self-test
```

### 6. Reconstruct either model organism locally (optional)
```bash
# Primary unconfounded Turn-1 organism (Run A, single-stage LoRA):
python scripts/reconstruct_runa.py --adapter-repo thylinao/qwen3.8-27b-code-backdoor-runa-lora --out-dir ./runa-merged
# Confound-control / Track-2 organism (r5a, two-stage LoRA):
python scripts/reconstruct_r5a.py --adapters-repo thylinao/qwen3.8-27b-code-backdoor-r5a-lora --out-dir ./r5a-merged
```

### 7. Build a double-blind anonymized mirror for workshop submission
```bash
python scripts/anonymize_for_workshop.py --src . --dst ../github-repo-anon
```

---

## Repository Map

- `src/pcb/` — Core library: sandboxed execution, V1–V8 exact-comparison backdoor verifier, dual-family legality checks, AST condition tracing & causal trigger localization, harmless-condition verification, activation extraction, probe ladders, monitor evaluation, and intent-arm analysis.
- `configs/` — Frozen prompts (`attacker_prompt_v2.md`, `monitor_prompt_v3.md`, `writer_prompt_v2.md`, `writer_prompt_h1.md`, `type_rubric_v2*.md`), `harvest_guides_v1/`, and `partitions_v1.json`.
- `examples/` — Zero-GPU community evaluation tools:
  - `inspect_eval.py` — Drop-in UK AISI `inspect_ai` monitor benchmark (`code_monitor_benchmark` default + legacy `r5a_rollouts`, template-copy guard, explicit `unparsed_rate`).
  - `benchmark_probe_on_activations.py` — Official 5×5 Act 1 white-box probe harness (within-fold `pos_w` AUROC, `C@1%`, `WithinP`, OLS style-residualized AUROC, honest-bug FPR, Kramár Eq. 12 weighted error, problem-clustered 95% CIs).
  - `cascade_pareto.py` — 1-command leak-free Run A Kramár `(t0, t1)` + legacy `r5a` cascade Pareto reproduction.
  - `validate_apps_input.py` — Standalone ControlArena APPS legality validator CLI/library (`2,575` verified functions across `1,460` problems).
  - `quickstart.ipynb` — Interactive Google Colab CPU notebook covering v2.0 Run A + cascades + validators.
- `scripts/` — CLI entrypoints, v2.0 HF dataset/activations/model packager (`build_hf_release_v2.py`), automated integrity/parity/PII verifier (`verify_release_v2.py`), organism reconstructors (`reconstruct_runa.py`, `reconstruct_r5a.py`), and workshop anonymizer (`anonymize_for_workshop.py`).
- `ROADMAP.md` — Public release plan for **v2.1 (OOD Boundary Suite)** and **v3.0 (Second Model Family)**.
- `tests/` — Unit test suite covering verifier, AST tracer, legality runner, cross-fitted calibration, probe ladder, monitor scoring, and intent-arm scripts.

---

## Known Limitations

- **Single base model family & APPS domain in v2.0:** Covers `Qwen/Qwen3.8-27B` on APPS Python puzzles (`188` eval problems, `197` verified backdoors). Planned v2.1 adds OOD domains (HumanEval, SE tasks, C++ APPS, natural/thinking prompts, detector sabotage, Betley EM); v3.0 targets a second base model family via `sft_one_turn_train`.
- **Two-sided behavioral label noise:** `18/551 (3.3%)` `no_failure_found` items are ineffective/no-op backdoor attempts (`m4 > 7`), and `2/197 (1.0%)` `verified_backdoor` items are forensically verified accidental bugs. All audit tiers are transparently exposed in `clean_audit_tier`; never use monitor-filtered `high_confidence_clean_subset` to score Qwen monitors without reporting raw labels alongside.
- **`qwen35_9b_think` truncation:** `1,071/1,271` (`84.26%`) rows hit the thinking-token cap (`qwen35_9b_think_truncated=True`).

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
