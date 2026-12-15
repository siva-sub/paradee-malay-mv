> **GitHub mirror:** the `.pt` checkpoint files are not committed to GitHub. They are in the Hugging Face release at `compact/checkpoints/{text_s+mlp_ml, vh2_ml_full, vh2_ml_fullgan}/last.pt` (and in the full package download). This README documents them.

# Compact-model checkpoints (PyTorch)

These are the `last.pt` checkpoints from the compact-model run, with optimizer
state, so training can be resumed with the scripts in `../../train/`.

| path | stage | steps | size | notes |
| --- | --- | ---: | ---: | --- |
| `text_s+mlp_ml/last.pt` | text side (`TextStudent("s+mlp")`) | 8,000 | 49 MB | held `l_dur 0.094`, `l_f0 0.228`, `l_n 0.851`, `l_asr 0.0112` |
| `vh2_ml_full/last.pt` | decoder + v2 head (non-GAN) | 30,000 | 42 MB | DTW 0.688 vs teacher |
| `vh2_ml_fullgan/last.pt` | decoder + v2 head (GAN) | 10,000 | 80 MB | DTW 0.677; exported model comes from this checkpoint |

To resume:
- text: `train_text_ml.py s+mlp --steps 8000 --bs 32 --tag _ml --init-from ...`
  (or just place the checkpoint at `checkpoints/text_s+mlp_ml/last.pt` under the run dir)
- decoder: `train_vhead_ml.py ... --tag 2_ml_full` / `--tag 2_ml_fullgan`
  (resumes automatically from `last.pt`; the GAN checkpoint contains the
  discriminator and its optimizer too).
- export: `export_paradee_v1_2.py checkpoints/vh2_ml_fullgan/last.pt --text checkpoints/text_s+mlp_ml/last.pt --config config_ml.json --voices ...`
