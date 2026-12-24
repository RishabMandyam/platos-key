# Pilot: do AI models of the same mouse retina share blind spots?

Public data only (openretina checkpoints and Hoefling 2024 data, CC BY-SA 4.0).

- `tw.py <cnn|cnn_old|gru|lnp> <seconds>`: builds impostor clips for one model and scores them with all four. Outputs are in `results/`.
- `real.py`: checks whether model disagreement tracks error on recorded test responses (2 recordings).

Both scripts expect these files in the working directory, from https://huggingface.co/datasets/open-retina/open-retina :

| Local name | Source path |
|---|---|
| `cnn.ckpt` | `model_checkpoints/2026-03-09/hoefling_2024_cnn_low_res.ckpt` |
| `cnn_old.ckpt` | `model_checkpoints/27-11-2025/hoefling_2024_base_low_res.ckpt` |
| `gru.ckpt` | `model_checkpoints/2026-03-09/hoefling_2024_gru_low_res.ckpt` |
| `lnp.ckpt` | `model_checkpoints/2026-09-07/hoefling_2024_lnp_low_res.ckpt` |
| `rgc_natstim_18x16_joint_normalized_2024-01-11.pkl` | unzip `euler_lab/hoefling_2024/stimuli/rgc_natstim_18x16_joint_normalized_2024-01-11.zip` |
| `sub.h5` | `euler_lab/hoefling_2024/responses/rgc_natsim_subset_only_naturalspikes_2024-08-14.h5` |

Python 3.12 with `openretina==1.1.1`. Pilot scale: 8 clips, 1 optimisation run per clip.

Known problems, kept here for the record: `gru.ckpt` has recurrence switched off, so it is a larger CNN. `real.py` does not mirror the movie for left-eye recordings and is replaced by `research/recorded-check/check.py`.
