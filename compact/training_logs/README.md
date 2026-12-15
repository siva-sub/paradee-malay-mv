# Compact-model training logs

- `compact_prepare.log` — Paradee-1.3 download, heldout split, init load check.
- `compact_extract.log` — teacher shard extraction for 14 voices × {train, held}.
- `train_text.log` — text-side training (8,000 steps) and held-out eval.
- `train_vhead.log` — decoder/head training (30,000 steps) and eval.
- `train_vhead_gan.log` — GAN stage (10,000 steps) and eval.
- `final_export.log` — ONNX export checks, int8/fp32 sizes and 1-thread speed.
- `compact_eval_gain.log` — local parent-vs-compact eval with gain-calibrated model.
- `compact_eval_final_modal.log` — final Whisper large-v3 CER + UTMOS run.
- `config_ml.json`, `init_report.json` — export config and Paradee-1.3 init check.

Checkpoints remain on the Modal volume `paradee-malay-mv` at
`/malay/run/checkpoints/` (`text_s+mlp_ml`, `vh2_ml_full`, `vh2_ml_fullgan`).
