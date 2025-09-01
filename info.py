#!/usr/bin/env python
# analyze_nifti.py

import os
import argparse

import nibabel as nib
import numpy as np

def main():
    parser = argparse.ArgumentParser(
        description="Extrai shape, spacing e intensidades de um NIfTI para legenda 3D"
    )
    parser.add_argument(
        "nifti_path", 
        help="Caminho para o arquivo NIfTI (ex.: pred_mask_mio_patient101_4d.nii.gz)"
    )
    args = parser.parse_args()

    nii = nib.load(args.nifti_path)
    data = nii.get_fdata()
    shape = data.shape[:3]
    spacing = nii.header.get_zooms()[:3]

    min_int, max_int = float(data.min()), float(data.max())
    normalized = (min_int >= 0.0 and max_int <= 1.0)

    print(f"Renderizações 3D do miocárdio – {os.path.basename(args.nifti_path)}")
    print(f"Volume: {shape[0]} × {shape[1]} × {shape[2]} voxels.")
    print(f"Espaçamento: {spacing[0]:.5f} × {spacing[1]:.5f} × {spacing[2]:.1f} mm/voxel.")
    if normalized:
        print("Intensidades: normalizadas em [0,1] para realce de contornos.")
    else:
        print(f"Intensidades: intervalo [{min_int:.3f}, {max_int:.3f}].")
    print("Malha: extração de superfície em passo igual ao espaçamento.")

if __name__ == "__main__":
    main()
