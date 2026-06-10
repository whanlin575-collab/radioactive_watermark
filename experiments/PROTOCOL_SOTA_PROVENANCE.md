# Training-data provenance — SOTA experiment protocol (reviewer walk-through)

This document is the **logical spine** for three scripts:

| Script | Question | Primary output |
|--------|----------|----------------|
| `run_dilution_sweep.py` | At fixed compute budget \(T\), how small can \(\rho = N_{\mathrm{wm}}/N_{\mathrm{tot}}\) be before the fine-tuned model is no longer detectable? | `results/dilution_sweep/<ts>/checkpoint.json` — per-\(\rho\) AUC / TPR / \(p\)-value, headline \(\rho^\*\) |
| `run_min_query_curve.py` | After a standard LoRA+WBI fine-tune on 200 WM images, how many **black-box** generations \(n\) does an auditor need? | `results/min_query_curve/<ts>/checkpoint.json` — bootstrap mean/std of AUC, headline \(n^\*\) |
| `run_finetuning_coverage.py` | Does the mechanism survive **few-shot LoRA**, **full-FT “DreamBooth-style”**, and where does **Textual Inversion** (UNet frozen) sit as a boundary? | `results/finetuning_coverage/<ts>/checkpoint.json` |

---

## Shared threat model (all three)

1. **Data owner** chooses secret spectral carrier \(\mathbf v_w\) (unit norm in latent space \(\mathbb R^{D}\), \(D=4\times64\times64\) for SD1.x/2.1-base @512).
2. **Watermarking (DM1):** \(\tilde z = z + \beta \mathbf v_w\), decode to pixels (semantic injector).
3. **Attacker** fine-tunes a public SD checkpoint on a **mixed** training set (dilution script makes the mixture explicit; other scripts use 100% WM).
4. **Training objective (DM2):** MNT + WBI — target noise \(\epsilon' = \epsilon - \delta \mathbf v_w\) on WM samples only where applicable; UNet output includes trainable bias \(\mathbf b_w\) absorbing the constant part.
5. **Auditor (black box):** queries the suspect model with prompts \(\{c_i\}\), receives images \(\{x_i\}\), encodes \(\hat z_i = E(x_i)\), scores \(s_i = \langle \hat z_i - \mu_{\mathrm{clean}}, \mathbf v_w\rangle\), runs **Welch** two-sample test vs clean reference + ROC / AUC / TPR@FPR.

Constants are **locked** to the main benchmark: \(\beta=10\), \(\delta=5\), rank-16 LoRA, lr \(5\times10^{-5}\) (except full-FT lane), DDIM 50 steps, guidance 7.5, key/split seeds documented in `run_manifest.json`.

---

## Experiment A — Dilution sweep (`run_dilution_sweep.py`)

### Step-by-step derivation

1. **Fix** \(N_{\mathrm{wm}} = 200\) (watermarked images). **Do not** reduce \(N_{\mathrm{wm}}\) when \(\rho\) drops — otherwise we confound *pollution rate* with *sample-size / gradient noise floor*.
2. For target ratio \(\rho\), set \(N_{\mathrm{tot}} = \mathrm{round}(N_{\mathrm{wm}}/\rho)\), **clamped** by `--max-dilution-cap` (default 4000) so \(\rho_{\mathrm{eff}} = N_{\mathrm{wm}}/N_{\mathrm{tot}}\) is reported honestly when the cap binds.
3. **Compute budget:** choose `epochs` so  
   \[
   \texttt{epochs} \times \lfloor N_{\mathrm{tot}} / B \rfloor \approx T = 5000
   \]
   with batch \(B=8\) (same spirit as LSR full mode).
4. **Critical modelling choice — per-sample MNT mask:**  
   If MNT were applied to **clean dilution images**, \(\mathbf b_w\) would still be pulled toward \(-\delta \mathbf v_w\) and the sweep would be **vacuous** (AUC \(\approx\) constant in \(\rho\)).  
   We instead train with `MaskedLoRAFineTuner`: WM samples use MNT; clean dilution samples use the **standard** \(\epsilon\)-target. Then \(\mathbb E[\mathbf b_w]\) scales with effective WM mass \(\rho_{\mathrm{eff}}\), and detection power **should** decrease as \(\rho\) decreases. This is the threat model a reviewer expects for “data poisoning / rare stolen slice”.
5. **Detection:** same `full_detection` as `run_lsr_benchmark.py` — 100 suspicious gens vs 100 vanilla clean gens, same \(\mu_{\mathrm{clean}}\) and \(\mathbf v_w\).

### Headline statistic \(\rho^\*\)

Smallest **effective** \(\rho\) (among tested grid) with **AUC \(\ge 0.7\)** and **\(p<0.01\)** (liberal threshold for “still statistically usable”; tighten in paper if needed).

### Expected qualitative curve (to be replaced by measured numbers)

| \(\rho_{\mathrm{eff}}\) | Expected AUC (order-of-magnitude) |
|-------------------------|-------------------------------------|
| 1.00 | \(\approx 1.0\) |
| 0.50 | high 0.9s |
| 0.25 | ~0.9 |
| 0.10 | ~0.8 region |
| 0.05 | cliff region |
| 0.01 (if cap allows) | near chance if cap binds |

---

## Experiment B — Min-query curve (`run_min_query_curve.py`)

### Derivation

1. Train **one** standard WM LoRA (\(N=200\), 5000-step-equivalent) **or** reload cached weights under `results/min_query_curve/<ts>/lora_wm/`.
2. Draw **two pools** of size \(N_{\mathrm{pool}}=500\): suspicious (fine-tuned pipe) vs clean (vanilla pipe). Encode once → latent scores — **expensive part done once**.
3. For each query budget \(n \in \{5,10,20,50,100,200,500\}\): repeat \(B\) bootstrap draws (default \(B=100\)); each draw subsamples \(n\) scores without replacement from each pool; compute AUC, Welch \(p\), TPR@1%FPR.
4. Report mean, std, 5–95% AUC percentiles, and **success rate** \(\Pr[\text{AUC}\ge0.95 \land p<0.01]\).

### Headline \(n^\*\)

Smallest \(n\) with success-rate \(\ge 0.95\) **and** mean AUC \(\ge 0.95\).

---

## Experiment C — Fine-tuning coverage (`run_finetuning_coverage.py`)

### C1 — Few-shot LoRA (\(N\in\{5,10,30\}\))

Same LoRA+WBI trainer; steps scaled with \(N\). Expect monotonic **graceful** degradation (not cliff at \(N=10\)) if WBI carries the global bias.

### C2 — “DreamBooth-style” full UNet FT

`use_full_finetune=True`, lower LR (\(2\times10^{-6}\)), \(N=30\), prompts prefixed with `a sks photo of …` (instructional token without full prior-preservation loss — boundary is **aggressive UNet motion + small \(N\)**, not a faithful DB reproduction).

### C3 — Textual Inversion (UNet frozen)

Only the new token embedding moves. **Expected negative or weak-positive result** — this is a *methodological boundary*: constant latent shift cannot be stored in a single embedding row; paper should celebrate this as an honest scope delimiter.

---

## Reproducibility knobs

- `RADIO_MODEL_DIR` — absolute path to SD weights (`stable-diffusion-v1-4`, `…-v1-5-main`, `…-2-1-base`).
- `RADIO_WORK_DIR` — per-run workspace; `results/` must be writable; symlinks point back to code + `data/` + `annotations/`.
- `ALIGN_CAPTION_FILE` — COCO captions JSON (default `annotations/captions_train2017.json`).

---

## Launch (three GPUs, three base models)

See `/root/autodl-tmp/runs/sota-provenance/launch_three_bases.sh`.

Logs: `runs/sota-provenance/logs/<base_tag>.log`.
