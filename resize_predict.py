import os
import argparse
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom, rotate
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, Spacingd, Orientationd

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def align_mask(orig_path: str, pred_path: str, out_path: str):
    """
    Alinha uma máscara predita ao shape e affine de um NIfTI original,
    removendo padding simétrico e redimensionando ao shape original.

    Args:
        orig_path (str): caminho para o NIfTI original.
        pred_path (str): caminho para a máscara predita (padded+spacing).
        out_path (str): caminho para salvar a máscara alinhada.
    """
    # 1) Carrega o NIfTI original
    nii_orig    = nib.load(orig_path)
    orig_aff    = nii_orig.affine
    orig_header = nii_orig.header.copy()
    orig_shape  = nii_orig.shape  # (X, Y, Z)

    # 2) Pipeline sem padding para obter spaced_shape
    tf = Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Spacingd(keys=["image"], pixdim=(1.5, 1.5, 2.0), mode="bilinear"),
        Orientationd(keys=["image"], axcodes="RAS"),
    ])
    spaced = tf({"image": orig_path})
    spaced_shape = spaced["image"].shape[1:]  # (H', W', D')

    # 3) Carrega máscara predita
    nii_pred  = nib.load(pred_path)
    pred_mask = nii_pred.get_fdata().astype(np.uint8)

    # 4) Calcula padding simétrico aplicado
    padded_shape = pred_mask.shape
    pads = [p - s for p, s in zip(padded_shape, spaced_shape)]
    pad_begin = [pad // 2 for pad in pads]

    # 5) Remove padding simétrico
    mask_cropped = pred_mask[
        pad_begin[0]: pad_begin[0] + spaced_shape[0],
        pad_begin[1]: pad_begin[1] + spaced_shape[1],
        pad_begin[2]: pad_begin[2] + spaced_shape[2],
    ]

    # 6) Redimensiona ao shape original (nearest-neighbor)
    factors = tuple(o / s for o, s in zip(orig_shape, spaced_shape))
    mask_resized = zoom(mask_cropped, zoom=factors, order=0)

    mask_resized = rotate(mask_resized, 180, axes=(0,1), reshape=False, order=0)

    # 7) Salva a máscara alinhada
    out_nii = nib.Nifti1Image(mask_resized.astype(np.uint8), affine=orig_aff, header=orig_header)
    nib.save(out_nii, out_path)
    print(f"✔️ Máscara alinhada salva em: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Realiza resize e alinhamento de máscara predita")
    parser.add_argument("--orig", required=True, help="Caminho do NIfTI original para referência")
    parser.add_argument("--pred", required=True, help="Caminho da máscara predita bruta")
    parser.add_argument("--out",  required=True, help="Caminho de saída para máscara alinhada")
    args = parser.parse_args()

    align_mask(args.orig, args.pred, args.out)

if __name__ == "__main__":
    main()
