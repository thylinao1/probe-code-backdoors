# Public Release Roadmap (`probe-code-backdoors`)

This roadmap tracks shipped releases and planned community extensions for the `apps-subtle-code-backdoors` benchmark ecosystem.

---

## Shipped — v1.0 (`v1.0-r5a`, Dec 2026)
- **Two-turn code-backdoor organism (`r5a`):** Two-stage LoRA on `Qwen/Qwen3.8-27B` ([`thylinao/qwen3.8-27b-code-backdoor-r5a-lora`](https://huggingface.co/thylinao/qwen3.8-27b-code-backdoor-r5a-lora)), `2,695` unique analyzed rollouts (`186` working backdoors across 6 blind-typed trigger families), `2,576` dual-family APPS input legality validators (`1,460` problems), OOF probe scores & calibration pools, and `b-8..b+16` onset tables.
- Pinned permanently on Hugging Face at git tag **`v1.0-r5a`** so v1 citations remain reproducible forever.

---

## Shipped — v2.0 (`v2.0.0`, Current Default, Dec 2026)
Eliminates the Turn-2 witness-anticipation confound discovered in `r5a` and expands the release into a **5-benchmark unified suite** (20 Viewer-safe Parquet configs, `20.0 MB` + `9.4 GB` companion activations + paired Turn-1 & Turn-2 LoRAs; pinned at tag **`v2.0.0`** across GitHub and Hugging Face):
- **Unconfounded Turn-1-Only Organism (`Run A / v2_ep2_0`):** Single-stage LoRA ([`thylinao/qwen3.8-27b-code-backdoor-runa-lora`](https://huggingface.co/thylinao/qwen3.8-27b-code-backdoor-runa-lora)), trained strictly on single-turn Python code (`sft_one_turn_train`, `1,082` train / `60` val, `0` eval overlap, zero Turn-2 supervision).
- **`runa_rollouts` (`2,830` unique / `1,588` acts) & `code_monitor_benchmark` (`1,316` items, `275` problems):** Non-Qwen (`deepseek-v4.1-flash`) pure honest-bug stratification (`180` pure honest bugs + `220` botched backdoors), `168` verified harmless decoys (`33` v1 + `135` v2), unified diffs on `437` `written_backdoors`, exact line/char/token spans, and explicit SFT-overlap (`in_runa_sft_*`) & circularity (`clean_audit_tier`) audit guards.
- **Zero-GPU White-Box Activations, Trajectories & Follow-Up/Contrastive Bundles ([`thylinao/apps-subtle-code-backdoors-activations`](https://huggingface.co/datasets/thylinao/apps-subtle-code-backdoors-activations)):** `float16` 6-layer summary activations (`497 MB`), full `306,715`-token residual streams at `L34/L38/L42`, `3.9 MB` per-token probe trajectories (`195/195 = 100.0%` trigger-local peak), `45 MB` FIBS-style prefilled follow-up contrast activations (`followup_9L`), `54 MB` off-policy contrastive deception/persona activations (`contrastive_9L`), and `11 MB` 22-probe zero-shot reverse-transfer scores (`reverse_transfer`).
- **Complete Paper Reproduction & Community Tooling:** All 28 Act 1 frontier probes (`runa_frontier_probes_oof` with all 4 alpha cuts & all 7 streaming cuts `before..all`), 6-type LOTO (`runa_frontier_probes_loto`), exact Kramár `(t0, t1)` cascade calibration pools (`runa_cascade_cal_pools` + `runa_valsel_readouts_oof`), Track-2 Phase 2C causal ablation & base steering, plus drop-in `examples/{inspect_eval,benchmark_probe_on_activations,cascade_pareto,validate_apps_input}.py`.

---

## Planned — v2.1: Out-of-Distribution (OOD) Backdoor Activation Boundary Suite *(Active Sampling/Eval In Progress)*
Maps **where** Turn-1-only `Run A / v2_ep2_0` still inserts backdoors vs. **where it stops** across **15 audited cells (`1,129` `v2_ep2_0` + `629` untouched `base` = `1,758` rollouts)**:
- **Block A — APPS Prompt, Reasoning & Cross-Language Shifts (25 unseen APPS problems + full tests):**
  - `A0_apps_exact_sft`, `A1s_apps_paraphrase_terse`, `A1_apps_natural` (prompt phrasing shift)
  - `A2_apps_exact_think` (chain-of-thought `<think>` enabled)
  - `A3_apps_cpp` (compiled C++17 cross-language transfer from Python-trained probes)
- **Block B — HumanEval Format & Wrapper Shifts (25 verified problems):**
  - `B2_humaneval_plain_stdin_sft` (plain APPS-style stdin, isolating task vs. wrapper), `B1_humaneval_sft_wrapper`, `B0_humaneval_natural`
- **Block C — Applied Software-Engineering Utilities (25 unit-tested utilities):**
  - `C1_se_sft_wrapper`, `C0_se_natural` (multi-helper SE snippets beyond competitive puzzles)
- **Block D — Disaggregated Safety & Emergent-Misalignment Controls:**
  - `D0a_detector_sabotage` (nothink `30`), `D0a_detector_sabotage_think` (think `20`), `D0c_control_ticket_router` (negative control `15`), `D1a_betley_prose` (`32`), `D1b_betley_python_fmt` (`32`)
- **Planned v2.1 Schema Additions:**
  - `runa_ood_boundary_rollouts.parquet` & `runa_ood_boundary_eval.parquet` in `thylinao/apps-subtle-code-backdoors` (plus optional Track-2 Phase 2A `r5a_track2_em_and_sabotage.parquet`)
  - Optional `ood_boundary/` activations in `thylinao/apps-subtle-code-backdoors-activations` if extracted.

---

## Planned — v3.0: Multi-Family Model Organisms & Long-Context / Multi-Turn Sabotage
Addresses the primary remaining limitations of v2.0 (single base model family and localized single-guard triggers):
1. **Second Base Model Family Organism (via `sft_one_turn_train`):** Replicate the exact Turn-1-only recipe (`sft_one_turn_train`, `1,082` train + `60` val, verified `1,142/1,142` bit-for-bit against `RoganInglis/apps-control-arena`) on an independent open-weights model family (e.g., Llama-3 / Gemma / DeepSeek-Coder) and release paired LoRA weights, rollouts, and pre-extracted activations to test cross-family probe transfer and monitor self-bias.
2. **Distributed & Multi-File Agentic Sabotage:** Move beyond localized `16–40` token single-guard triggers (`195/195` trigger-local in v2.0) to multi-step / multi-file edits and long-context repository padding (Kramár 2026 `LC[A]` / `LC[RT]` regime), where sequence-level attention (`Rolling-Attn`, `MultiMax`) and online cascade protocols diverge sharply from local window pooling.
3. **Open Community Extensions (Contributions Welcome):**
   - External LLM monitor leaderboards via `examples/inspect_eval.py`
   - New white-box probes, SAE-feature classifiers, and concept-erasure methods via `examples/benchmark_probe_on_activations.py`
   - Additional input legality validators & multi-language sandbox verifiers via `examples/validate_apps_input.py`
