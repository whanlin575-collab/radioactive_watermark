"""Build the v-erasure ablation 3-bar figure for ch7 limitations."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if len(sys.argv) < 3:
    print("usage: build_v_erasure_figure.py <input_json> <output_png>", file=sys.stderr)
    sys.exit(1)
in_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])

data = json.loads(in_path.read_text())["scenarios"]
labels = ["(i) Raw z_gen\n(method as designed)",
          "(ii) Known-v erasure\n(attacker knows v)",
          "(iii) Random-v erasure\n(attacker uses random direction)"]
keys = ["raw_zgen", "known_v_erasure", "random_v_erasure"]
aucs = [data[k]["auc"] for k in keys]
tprs = [data[k]["tpr_at_fpr_001"] for k in keys]
colors = ["#2E79B5", "#C04848", "#1F8A65"]

fig, ax = plt.subplots(1, 2, figsize=(10.0, 4.0))

x = np.arange(len(labels))
width = 0.6

ax[0].bar(x, aucs, width, color=colors, edgecolor="#222", linewidth=0.5)
ax[0].axhline(0.5, color="#666", ls=":", lw=1.0, label="random baseline")
ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=8.5)
ax[0].set_ylabel("AUC")
ax[0].set_ylim(0, 1.05)
ax[0].set_title("(A) Detection AUC under attacker latent post-processing")
for xi, v in zip(x, aucs):
    ax[0].text(xi, max(v, 0.02) + 0.02, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")
ax[0].legend(fontsize=8)

ax[1].bar(x, [t * 100 for t in tprs], width, color=colors, edgecolor="#222", linewidth=0.5)
ax[1].set_xticks(x); ax[1].set_xticklabels(labels, fontsize=8.5)
ax[1].set_ylabel("TPR @ FPR = 1%  (%)")
ax[1].set_ylim(0, 105)
ax[1].set_title("(B) TPR@1% under attacker latent post-processing")
for xi, v in zip(x, tprs):
    ax[1].text(xi, v * 100 + 2, f"{v*100:.0f}%", ha="center", fontsize=9, fontweight="bold")

fig.suptitle("v-erasure ablation: detection holds iff carrier v remains an auditor private key",
             fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.93))
out_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_path, dpi=180)
fig.savefig(out_path.with_suffix(".pdf"))
print(f"Wrote {out_path}")
