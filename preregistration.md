# Pre-Registration (Merged & Frozen): Priors, Not Feedback — Decomposing Where LLM Agents Gain in Architecture Search

**Protocol Version:** `v2.0-osf-ready` (Consolidates `2026-09-24` H1–H7 & `2026-10-25` `v1.0-final` H1–H4)  
**Target Venues:** AutoML Conference / ICLR–NeurIPS Agents & AutoML Workshop (Journal fallback: TMLR)  
**Exploratory Prior Data Policy:** All trajectories collected prior to this `v2.0-osf-ready` protocol (including `2026-09-24` v0.1–v0.7 runs and `2026-10-25`/`2026-10-26` $K=10$, 50-step exploratory decomposition runs) are explicitly labeled **exploratory** and will not be pooled with confirmatory final runs.

---

## 1. Central Research Question

> *"When an LLM agent searches over neural architectures and hyperparameters under matched compute budgets, does any observed advantage originate from pre-trained domain priors (e.g., sensible learning rates and positional encoding choices) or from active sequential learning from quantitative experimental feedback?"*

---

## 2. Formal Pre-Registered Hypotheses (Unified Family)

All confirmatory tests use **strictly matched seeds** ($N=10$ seeds: `[42, 101, 202, 303, 404, 505, 606, 707, 808, 909]`), **$K=20$ proposals per trajectory**, and **3 tasks** (`dyck`, `fsm`, `abs_position`).

* **$H_1$ (Semantic Prior Effect — Task Naming):** Naming the task ($D_{\text{named}}$) vs. anonymizing the task ($D_{\text{anonymized}}$) changes the candidate proposal distribution (e.g., RoPE frequency on Dyck-4) and final holdout test loss ($L^*_{\text{test}}$).
* **$H_2$ (Feedback Sensitivity Effect — Real vs. Shuffled History):** LLM agents provided with real loss history ($D_{\text{real}}$) outperform agents provided with randomly shuffled past performance history ($D_{\text{shuffled}}$).
  * *Null ($H_{2,0}$):* $L^*_{\text{test}}(\text{Real}) = L^*_{\text{test}}(\text{Shuffled})$ (proposals are invariant to quantitative numerical feedback).
* **$H_3$ (Reasoning Loop vs. Zero-Shot Static Prior):** Active sequential LLM reasoning (`llm_named_real`) outperforms uniform random sampling from the LLM's zero-shot proposal distribution (`prior_sampler`) and zero-shot no-history prompting (`llm_named_none`).
* **$H_4$ (Inductive Bias Friction on Anti-Prior Tasks):** On `abs_position` (deterministic targets at even absolute indices where RoPE underperforms learned/absolute embeddings), semantic priors towards RoPE cause negative transfer relative to classical `tpe` and `random`.
* **$H_5$ (Parameter-Name Prior Effect):** Obfuscating parameter names (`llm_obfuscated_real`) removes parameter-keyword priors (e.g., `lr`, `pos_encoding="rotary"`) and degrades performance relative to `llm_named_real`.
* **$H_6$ (Sensible Defaults & Warm-Start Baselines):**
  * **$H_{6a}$:** A simple `"sensible_defaults"` baseline (`lr=1e-3`, `pos_encoding="rotary"`, random rest) matches or approaches `llm_named_real` at zero LLM inference cost.
  * **$H_{6b}$:** `tpe_warm` (TPE warm-started with 3 zero-shot LLM proposals) matches or outperforms `llm_named_real` under equal total wall-clock and equal training GPU-second budgets.
* **$H_7$ (OOD Generalization & Metacognitive Calibration):**
  * **$H_{7a}$ (OOD Gap):** On harder OOD splits (`ood_seq_len=192`, Dyck depth `[7, 12]`, FSM $|S|=16$), LLM-selected architectures do not achieve a smaller relative generalization gap $\text{Gap}_{\text{rel}} = (L_{\text{OOD}} - L_{\text{val}}) / L_{\text{val}}$ than classical baselines once search space and compute are matched.
  * **$H_{7b}$ (Calibration):** Single-agent LLM predicted improvement $\widehat{\Delta L}$ exhibits poor calibration (high MAE and low/negative Spearman $\rho$ against actual $\Delta L$).

---

## 3. Experimental Arms & Matched Search Space

All arms sample exclusively from the single-source-of-truth grid in [search_space.py](file:///c:/Users/goldy/Desktop/Researchpapers/Research_Paper_1_AI_Improves_AI/search_space.py) (with `d_model` $\in \{128, 256, 512\}$; any off-grid LLM proposal is rejected). All parameters are locked in [config.yaml](file:///c:/Users/goldy/Desktop/Researchpapers/Research_Paper_1_AI_Improves_AI/config.yaml).

| Arm Name | Type | Task Framing | Feedback Context | What it Isolates |
| :--- | :--- | :--- | :--- | :--- |
| **`random`** | Classical | N/A | None | Uniform random search floor |
| **`sensible_defaults`** | Heuristic | N/A | None | `lr=1e-3`, `pos_encoding="rotary"`, random rest |
| **`tpe`** | Classical | N/A | Bayesian KDE | Multivariate Optuna TPE ($n_{\text{startup}}=3$) |
| **`evolutionary`** | Classical | N/A | Fitness selection | Tournament Genetic Algorithm |
| **`prior_sampler`** | Hybrid | Named | None | Pure zero-shot LLM prior without sequential loop |
| **`tpe_warm`** | Hybrid | N/A | Bayesian + Warm | TPE warm-started with 3 zero-shot LLM proposals |
| **`llm_named_real`** | LLM | Named | Real history | Full LLM agent |
| **`llm_anonymized_real`** | LLM | Anonymized | Real history | Isolates feedback learning without task-name prior |
| **`llm_named_shuffled`** | LLM | Named | Shuffled losses | Isolates whether LLM uses quantitative loss feedback |
| **`llm_named_none`** | LLM | Named | None (Zero-shot) | Pure prior without historical context |
| **`llm_obfuscated_real`** | LLM | Obfuscated | Real history | Removes parameter-name semantic priors |

### Models
* **Primary Open Model:** `Qwen/Qwen2.5-7B-Instruct` (4-bit quantization).
* **Secondary Open Model:** `meta-llama/Llama-3.1-8B-Instruct` or `google/gemma-2-9b-it` (4-bit quantization) so conclusions do not rest on a single model family.

---

## 4. Benchmark & Evaluator Protocol

* **Data Splits (`N_train=10,000`, `N_val=500`, `N_test=500`, `N_ood=500`):** SHA-256 deduplicated splits with `seq_len=128` (ID) and `ood_seq_len=192` (OOD).
* **Structural Loss Masking:** Cross-entropy loss and accuracy are computed **only on structural target positions** (`batch_masks`, i.e., closing brackets on `dyck`, even-index targets on `abs_position`, and all state transitions on `fsm` against $1/16$ chance), eliminating uniform distractor noise ($\ln(1004) \approx 6.9$ nats).
* **Training Horizon:** Candidate steps raised from 50 to converged horizon (verified across 500 / 1,000 / 2,000 steps so `train_loss < val_loss`).

---

## 5. Statistical Analysis & Compute Budgets

1. **Headline Metric (Unbiased Selection):** Each trajectory's validation winner is retrained across **$R=5$ fresh independent seeds** on the uncorrupted holdout test split (`unbiased_incumbent_test_loss`).
2. **Paired Tests & Multiplicity Control:** Two-sided **Wilcoxon Signed-Rank Test** on seed-matched differences, **Paired Cohen's $d_z$**, **95% Bootstrap CIs** (2,000 resamples), and **Holm-Bonferroni Step-Down FWER Correction** ($\alpha = 0.05$).
3. **Three Matched Compute Budgets:** Anytime curves reported against:
   1. Equal Iteration Horizon ($K=20$)
   2. Equal Training GPU-Seconds
   3. Equal Total Wall-Clock Seconds (Training GPU + LLM autoregressive inference)
4. **Integrity & Failure Policy:** Traces must pass [tools/audit_traces.py](file:///c:/Users/goldy/Desktop/Researchpapers/Research_Paper_1_AI_Improves_AI/tools/audit_traces.py) with `COMPLETE_VALID`. Failed evaluations log `val_loss=None` and never use sentinel values or silent fallbacks.
