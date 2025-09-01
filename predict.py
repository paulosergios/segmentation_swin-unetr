import subprocess
import os
import argparse
import torch
import numpy as np
import nibabel as nib
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, NormalizeIntensityd,
    Spacingd, Orientationd, DivisiblePadd, ToTensord
)
from monai.inferers import sliding_window_inference
from model_transformer import build_transformer_3d_model

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# === PARSE ARGS ===
p = argparse.ArgumentParser()
p.add_argument("--input",           required=True, help="Caminho do frame .nii.gz")
p.add_argument("--raw_output",      required=True, help="Onde salvar máscara bruta")
p.add_argument("--aligned_output",  required=True, help="Onde salvar máscara alinhada")
p.add_argument("--model_path",      default="./best_transformer3d_model_mio.pth")
args = p.parse_args()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = build_transformer_3d_model(num_classes=1).to(DEVICE)
model.load_state_dict(torch.load(args.model_path, map_location=DEVICE))
model.eval()

transforms = Compose([
    LoadImaged(keys=["image"]),
    EnsureChannelFirstd(keys=["image"]),
    Spacingd(keys=["image"], pixdim=(1.5,1.5,2.0), mode="bilinear"),
    Orientationd(keys=["image"], axcodes="RAS"),
    NormalizeIntensityd(keys=["image"]),
    DivisiblePadd(keys=["image"], k=32),
    ToTensord(keys=["image"]),
])

# --- PROCESSA SÓ O ARQUIVO PASSADO ---
inp = args.input
raw_out     = args.raw_output
aligned_out = args.aligned_output

# 1) inferência
data = transforms({"image": inp})
inp_tensor = data["image"].unsqueeze(0).to(DEVICE)
with torch.no_grad():
    roi    = inp_tensor.shape[2:]
    out    = sliding_window_inference(inp_tensor, roi_size=roi, sw_batch_size=1, predictor=model)
    pred   = torch.sigmoid(out).squeeze().cpu().numpy()
    mask   = (pred > 0.5).astype(np.uint8)

# 2) salva máscara bruta
ref = nib.load(inp)
os.makedirs(os.path.dirname(raw_out), exist_ok=True)
nib.save(nib.Nifti1Image(mask, ref.affine, ref.header), raw_out)
print(f"✔️ Predito: {raw_out}")

# 3) alinha / redimensiona via seu script existente
os.makedirs(os.path.dirname(aligned_out), exist_ok=True)
subprocess.run([
    "python", "resize_predict.py",
    "--orig", inp,
    "--pred", raw_out,
    "--out", aligned_out
], check=True)
print(f"✔️ Alinhado: {aligned_out}")
