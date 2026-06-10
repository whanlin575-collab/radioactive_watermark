# Experiment Figure/Table Provenance Check

Checked final thesis experiment assets against `final_table_picture/opening_snapshot/tables` and result JSON files.

## Updated in final doc
- Table 6.1: sourced from `table_01_main_audit.csv` and `table_02_baseline_protocol_aligned.csv`.
- Figures 6.1/6.2: replaced with conservative observation/trend figures (`fig13_auditability_observations_safe.png`, `fig11_n_audit_scaling_safe.png`).
- Table 6.2: sourced from `table_05_low_wr_frontier.csv` representative cells.
- Table 6.3: sourced from `table_07_multiuser.csv`.
- Table 6.4: sourced from `table_03_finetune_wbench.csv`, now includes CelebA/Pokemon/WikiArt.
- Figures 6.8/6.9 and Table 6.5: sourced from `v_erasure_ablation.json` and `boundary_attack_ablation_pokemon_n500_wr1.json`.

## Conservative wording decisions
- No universal feasibility boundary is claimed.
- Fig. 6.1 is an observation map, not a boundary proof.
- Fig. 6.2 is an empirical trend from Pokemon SNR/query sweeps, not a universal lower bound.
- Private-key experiments are statistical stress tests, not cryptographic hardness proofs.
