# Cross-Operator Radioactive Watermarks for LDMs

Reference implementation of the LSR (Latent Semantic Radioactivity)
framework for tracing fine-tuned latent diffusion models via radioactive
watermarks — dataset-ownership verification that survives fine-tuning.

```bash
git clone git@github.com:whanlin575-collab/radioactive_watermark.git
cd radioactive_watermark
```

> Large assets (Stable Diffusion weights, COCO images/annotations, experiment
> outputs) are **not** stored in git. See §2.2 for how to download them into
> the expected directory layout.

---

## 1. Repository layout

```
.
├── run_all_experiments.py        # Single entry point — selects/runs experiments
├── run_with_base_model.py        # Run any experiment on SD v1-4 / v1-5 / v2-1-base
├── protocol_alignment.py         # COCO prompt-split utility (shared by all runs)
├── baseline_registry.py          # Baseline tier registry (shared)
├── generate_paper_figures.py     # Read results/ and emit paper figures
├── generate_sota_tables.py       # Read results/ and emit LaTeX tables
│
├── experiments/                  # All runnable experiments live here
│   ├── run_lsr_benchmark.py             # P1–P9R: core LSR benchmark
│   ├── run_theory_experiments.py        # NE1–NE4: theory-driven experiments
│   ├── run_full_experiments.py          # E1–E5: full theoretical + empirical suite
│   ├── run_advanced_experiments.py      # E1–E3: impossibility / coupling / lineage
│   ├── run_adaptive_whitebox_attack.py  # White-box adaptive attack evaluation
│   ├── run_openworld_fpr.py             # Open-world FPR control
│   ├── run_protocol_aligned_suite.py    # Protocol-aligned baseline comparison
│   ├── run_multibit_sota_suite.py       # Multibit payload + attribution
│   ├── run_draw_benchmark.py            # DRAW baseline benchmark (optional)
│   └── run_security_eval.sh             # Shell wrapper for security suite
│
├── radioactive/                  # Core algorithm package (do not move)
│   ├── config.py
│   ├── core/                     # Injectors, carriers, detectors, codec
│   ├── train/                    # LoRA fine-tuner & dataset
│   ├── theory/                   # Impossibility / completeness / coupling
│   ├── game/  zkp/  pipeline/  utils/  experiments/
│
├── baselines/                    # External baseline repositories (auto-runnable)
│   ├── tree-ring-watermark-main/
│   ├── ROBIN-main/
│   ├── SERUM/
│   └── ZoDiac-master/
│
├── results/                      # All experiment outputs land here
│   ├── lsr/        ← run_lsr_benchmark.py
│   ├── theory/     ← run_theory_experiments.py
│   ├── full/       ← run_full_experiments.py
│   ├── advanced/   ← run_advanced_experiments.py
│   ├── security/   ← run_adaptive_whitebox_attack.py + run_openworld_fpr.py
│   ├── protocol_aligned/  ← run_protocol_aligned_suite.py
│   ├── multibit_sota/     ← run_multibit_sota_suite.py
│   ├── draw/              ← run_draw_benchmark.py
│   ├── figures/           ← generate_paper_figures.py
│   └── tables/            ← generate_sota_tables.py
│
├── paper/                        # LaTeX manuscript sources + figures
│   └── manuscript/
│
├── thesis/                       # Thesis LaTeX sources, figures, build scripts
├── thesis最终/                   # Final thesis .docx
│
├── data/         val2017/            # COCO val2017 images (gitignored)
├── annotations/  *.json              # COCO captions / instances (gitignored)
└── model/        stable-diffusion-v1-4/   # Stable Diffusion weights (gitignored)
```

---

## 2. Setup

### 2.1 Python environment

```bash
conda create -n radioactive python=3.10 -y
conda activate radioactive
pip install -r requirements.txt
```

GPU: a single CUDA GPU with ≥16 GB VRAM is sufficient for the quick mode;
the full paper-ready suite was run on a single RTX 5090 (~12 h wall-clock).

### 2.2 Required external assets

The following are NOT in the repository (too large; gitignored). Download
them into exactly these paths — all experiment scripts auto-detect them:

| Path | Source |
|---|---|
| `model/stable-diffusion-v1-4/` | `huggingface-cli download CompVis/stable-diffusion-v1-4 --local-dir model/stable-diffusion-v1-4` |
| `model/stable-diffusion-v1-5-main/` (optional) | `huggingface-cli download stable-diffusion-v1-5/stable-diffusion-v1-5 --local-dir model/stable-diffusion-v1-5-main` |
| `model/stable-diffusion-2-1-base/` (optional) | `huggingface-cli download stabilityai/stable-diffusion-2-1-base --local-dir model/stable-diffusion-2-1-base` |
| `data/val2017/` | `wget http://images.cocodataset.org/zips/val2017.zip && unzip val2017.zip -d data/` |
| `annotations/*.json` | `wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip && unzip annotations_trainval2017.zip` |

Only `stable-diffusion-v1-4` is required; the other two base models are only
needed for `run_with_base_model.py` cross-model runs. If a local model
directory is missing, the code falls back to the Hugging Face hub id
`runwayml/stable-diffusion-v1-5` (see `radioactive/runtime_paths.py`).

If you already have these assets elsewhere, symlink them into place.

ZoDiac baseline only: its perceptual loss needs
`baselines/ZoDiac-master/loss/rgb_watson_vgg_trial0.pth` (57 MB, gitignored);
obtain it from the upstream ZoDiac release ([arXiv:2401.04247](https://arxiv.org/abs/2401.04247)).

### 2.3 Sanity check

```bash
python -c "
from radioactive.config import RadioactiveConfig
import os
cfg = RadioactiveConfig()
print('model :', cfg.model_id, 'exists =', os.path.exists(cfg.model_id))
print('output:', cfg.output_dir)
print('data  :', os.path.exists('data/val2017'))
print('anns  :', os.path.exists('annotations/captions_train2017.json'))
"
```

---

## 3. Running experiments

All experiments are launched through the single orchestrator `run_all_experiments.py`.

### 3.1 List available experiments

```bash
python run_all_experiments.py --list
```

### 3.2 Run a single experiment

```bash
python run_all_experiments.py --run lsr            # P1-P9R LSR benchmark
python run_all_experiments.py --run theory_full    # NE1-NE4 theory experiments
python run_all_experiments.py --run adaptive       # white-box adaptive attack
```

### 3.3 Run a group

```bash
python run_all_experiments.py --run security       # adaptive + openworld
python run_all_experiments.py --run comparison     # protocol-aligned suite
python run_all_experiments.py --run paper_ready    # full paper-ready package
python run_all_experiments.py --run all            # everything
```

### 3.4 Dry-run (show plan only)

```bash
python run_all_experiments.py --dry-run --run all
```

### 3.5 Direct invocation (bypassing orchestrator)

Each experiment can also be launched directly:

```bash
python experiments/run_lsr_benchmark.py --caption-file annotations/captions_train2017.json
python experiments/run_theory_experiments.py --phase ne1 ne2
python experiments/run_adaptive_whitebox_attack.py --run-dir results/lsr/<run_id>
```

All scripts auto-resolve the project root and write into `results/<group>/<timestamp>/`.

### 3.6 Running on a different base model

`run_with_base_model.py` re-runs any experiment on SD v1-4 / v1-5 / v2-1-base
without modifying the experiment scripts (it temporarily swaps directories
under `model/` and restores them on exit):

```bash
python run_with_base_model.py --base v1-4 --run lsr
python run_with_base_model.py --base v1-5 --run lsr
python run_with_base_model.py --base v2-1-base --run lsr
# extra args are forwarded to run_all_experiments.py:
python run_with_base_model.py --base v1-5 --run paper_ready --seed 2025 --mode quick
```

Outputs are routed to per-base subdirectories under `results/` so runs do not
overwrite each other.

---

## 4. Reproducing the paper

```bash
# 1. Run the full paper-ready experiment set
python run_all_experiments.py --run paper_ready --seed 2025

# 2. Generate figures
python generate_paper_figures.py        # writes to results/figures/

# 3. Generate LaTeX tables
python generate_sota_tables.py          # writes to results/tables/
```

Total wall-clock: ~12 h on a single RTX 5090 (full mode), or ~2 h in
`--mode quick` for fast iteration.

---

## 5. Anonymous packaging (for double-blind submission)

Before zipping the repository for review, exclude:

```bash
tar czf submission.tar.gz \
  --exclude='paper'             \
  --exclude='results'           \
  --exclude='model'             \
  --exclude='data'              \
  --exclude='annotations'       \
  --exclude='__pycache__'       \
  --exclude='*.log'             \
  --exclude='.git'              \
  --exclude='.idea'             \
  .
```

The remaining tarball is roughly 80 MB (code only, including baseline
repositories), contains no author or institution identifiers, and is
fully self-contained for the reviewer to reproduce.

---

## 6. Code map (quick reference)

| Layer | File(s) | Purpose |
|---|---|---|
| Orchestrator | `run_all_experiments.py` | Single CLI; topo-sorts dependent experiments |
| Experiments  | `experiments/run_*.py`  | One script per experiment family |
| Shared utils | `protocol_alignment.py`, `baseline_registry.py` | Prompt splits, baseline tiers |
| Reporting    | `generate_paper_figures.py`, `generate_sota_tables.py` | Build figures/tables from `results/` |
| Algorithm core | `radioactive/core/*.py` | Carrier, injector, detector, codec |
| Training     | `radioactive/train/finetune.py` | LoRA fine-tuner with watermark bias injection |
| Theory       | `radioactive/theory/*.py` | Impossibility, completeness, coupling proofs |
| Baselines    | `baselines/*` | Tree-Ring, ROBIN, SERUM, ZoDiac (external repos) |
