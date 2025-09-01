# predict_all_frames.py

import os
import subprocess
from pathlib import Path

# Onde estão os splits gerados pelo split_4d_to_3d.py
FRAMES_DIR   = Path("frames_split")
# Pastas de saída; vamos criar a mesma estrutura de sub-pastas
RAW_DIR      = Path("frames_pred_raw")
ALIGNED_DIR  = Path("frames_pred_aligned")

for frame_path in sorted(FRAMES_DIR.rglob("*.nii.gz")):
    # ex: frames_split/patient101/patient101_frame_000.nii.gz
    rel = frame_path.relative_to(FRAMES_DIR)           # patient101/patient101_frame_000.nii.gz
    patient_folder = rel.parent                        # patient101
    fname          = rel.name                          # patient101_frame_000.nii.gz

    # monta onde cada predição bruta e alinhada vai ficar
    raw_out     = RAW_DIR     / patient_folder / f"pred_{fname}"
    aligned_out = ALIGNED_DIR / patient_folder / f"aligned_{fname}"

    raw_out.parent.mkdir(parents=True, exist_ok=True)
    aligned_out.parent.mkdir(parents=True, exist_ok=True)

    print(f"🧠 Segmentando {frame_path} → {raw_out}")
    subprocess.run([
        "python", "predict.py",
        "--input",      str(frame_path),
        "--raw_output", str(raw_out),
        "--aligned_output", str(aligned_out)
    ], check=True)
