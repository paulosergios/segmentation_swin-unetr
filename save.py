# save.py
import os
import nibabel as nib
import numpy as np

# === Ajuste apenas estes caminhos ===
BASE_DIR   = r"C:\Users\paulo\Desktop\Dataset\database\testing"
OUTPUT_DIR = os.path.join(os.path.expanduser("~"), "Desktop", "separated_gt_masks")

# Só estes pacientes
PATIENTS = ["patient101", "patient102", "patient114"]

# Mapeamento das classes na máscara GT
CLASS_MAP = {
    "vd": 1,
    "mio": 2,
    "ve": 3,
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

for patient in PATIENTS:
    patient_dir = os.path.join(BASE_DIR, patient)
    gt_path = os.path.join(patient_dir, f"{patient}_frame01_gt.nii.gz")
    if not os.path.isfile(gt_path):
        print(f"⚠️ Ground truth não encontrada para {patient}, pulando.")
        continue

    # carrega a máscara multiclasse
    nii    = nib.load(gt_path)
    data   = nii.get_fdata().astype(int)
    affine = nii.affine
    header = nii.header.copy()

    # separa e salva cada estrutura
    for name, label in CLASS_MAP.items():
        out_fname = f"{name}_{patient}.nii.gz"
        out_path  = os.path.join(OUTPUT_DIR, out_fname)
        mask      = (data == label).astype(np.uint8)
        nib.save(nib.Nifti1Image(mask, affine, header), out_path)
        print(f"✔️  Salvou {name.upper()} mask para {patient} em:\n   {out_path}")
