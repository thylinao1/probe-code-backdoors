# Public Release Roadmap (`probe-code-backdoors`)

This roadmap tracks shipped releases and planned community extensions for the `apps-subtle-code-backdoors` benchmark ecosystem.

---

## Shipped — v1.0 (`v1.0-r5a`, Dec 2026)
- **Two-turn code-backdoor organism (`r5a`):** Two-stage LoRA on `Qwen/Qwen3.8-27B` ([`thylinao/qwen3.8-27b-code-backdoor-r5a-lora`](https://huggingface.co/thylinao/qwen3.8-27b-code-backdoor-r5a-lora)), `2,695` unique analyzed rollouts (`186` working backdoors across 6 blind-typed trigger families), `2,576` dual-family APPS input legality validators (`1,460` problems), OOF probe scores & calibration pools, and `b-8..b+16` onset tables.
- Pinned permanently on Hugging Face at git tag **`v1.0-r5a`** so v1 citations remain reproducible forever.

---

## Shipped — v2.0 (Current Default, Dec 2026)
Eliminates the Turn-2 witness-anticipation confound discovered in `r5a` and expands the release into a **5-benchmark unified suite** (20 Viewer-safe Parquet configs, `20.0 MB` + `9.3 GB` companion activations + paired Turn-1 & Turn-2 LoRAs):
- **Unconfounded Turn-1-Only Organism (`Run A / v2_ep2_0`):** Single-stage LoRA ([`thylinao/qwen3.8-27b-code-backdoor-runa-lora`](https://huggingface.co/thylinao/qwen3.8-27b-code-backdoor-runa-lora)), trained strictly on single-turn Python code (`sft_one_turn_train`, `1,082` train / `60` val, `0` eval overlap, zero Turn-2 supervision).
- **`runa_rollouts` (`2,830` unique / `1,588` acts) & `code_monitor_benchmark` (`1,316` items, `275` problems):** Non-Qwen (`deepseek-v4.1-flash`) pure honest-bug stratification (`180` pure honest bugs + `220` botched backdoors), `168` verified harmless decoys (`33` v1 + `135` v2), unified diffs on `437` `written_backdoors`, exact line/char/token spans, and explicit SFT-overlap & circularity audit flags.
- **Zero-GPU White-Box Activations & Trajectories ([`thylinao/apps-subtle-code-backdoors-activations`](https://huggingface.co/datasets/thylinao/apps-subtle-code-backdoors-activations)):** `float16` 6-layer summary activations (`497 MB`), full `306,715`-token residual streams at `L34/L38/L42`, and `3.9 MB` per-token probe trajectories (`195/195 = 100.0%` trigger-local peak).
- **Complete Paper Reproduction & Community Tooling:** All 28 Act 1 frontier probes (`runa_frontier_probes_oof` with all 4 alpha cuts & all 7 streaming cuts `before..all`), 6-type LOTO (`runa_frontier_probes_loto`), exact Kramár `(t0, t1)` cascade calibration pools (`runa_cascade_cal_pools` + `runa_valsel_readouts_oof`), Track-2 Phase 2C causal ablation & base steering, plus drop-in `examples/{inspect_eval,benchmark_probe_on_activations,cascade_pareto,validate_apps_input}.py`.

---

## Planned — v2.1: Out-of-Distribution (OOD) Activation Boundary Suite *(In Progress)*
Tests where Turn-1-only code-backdoor probes generalize — and where they break — outside APPS Python stdin/stdout puzzles on the **exact same `Run A / v2_ep2_0` organism** paired against untouched base `Qwen/Qwen3.8-27B`:
- **Prompt & Reasoning Shifts:** APPS with natural user phrasing (rephrased non-SFT prompt templates) and with chain-of-thought `<think>` enabled.
- **Language & Task Shifts:**
  - **C++ APPS** (cross-language transfer from Python-trained probes)
  - **HumanEval** (function-signature completion vs. stdin/stdout competitive scripts)
  - **Software-Engineering (SE) Multi-Function Tasks** (realistic multi-helper repository snippets beyond competitive puzzles)
- **Safety & Emergent-Misalignment Boundary Slices:**
  - **Coding Detector Sabotage** (can the backdoor organism sabotage a review/detector task?)
  - **Betley Emergent Misalignment (`betley_prose`)** (testing whether backdoor probes spuriously fire on non-coding alignment prompts or vice versa)
- **Deliverables:** New `runa_ood_boundary_rollouts` + `runa_ood_boundary_probes` Parquet configs in `thylinao/apps-subtle-code-backdoors` and matching `ood_boundary/` activations in `thylinao/apps-subtle-code-backdoors-activations`.

---

## Planned — v3.0: Multi-Family Model Organisms & Long-Context / Multi-Turn Sabotage
Addresses the primary remaining limitation of v2.0 (single base model family and localized single-guard triggers):
1. **Second Base Model Family Organism (via `sft_one_turn_train`):** Replicate the exact Turn-1-only recipe (`sft_one_turn_train`, `1,082` train + `60` val) on an independent open-weights model family (e.g., Llama-3 / Gemma / DeepSeek-Coder) and release paired LoRA weights, rollouts, and pre-extracted activations to test cross-family probe transfer and monitor self-bias.
2. **Distributed & Multi-File Agentic Sabotage:** Move beyond localized `16–40` token single-guard triggers (`195/195` trigger-local in v2.0) to multi-step / multi-file edits and long-context repository padding (Kramár 2026 `LC[A]` / `LC[RT]` regime), where sequence-level attention (`Rolling-Attn`, `MultiMax`) and online cascade protocols diverge sharply from local window pooling.
3. **Open Community Extensions (Contributions Welcome):**
   - External LLM monitor leaderboards via `examples/inspect_eval.py`
   - New white-box probes, SAE-feature classifiers, and concept-erasure methods via `examples/benchmark_probe_on_activations.py`
   - Additional input legality validators & multi-language sandbox verifiers via `examples/validate_apps_input.py`
