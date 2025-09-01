import os
import numpy as np
import nibabel as nib

def merge_patient_frames_to_4d(patient_path, output_dir, estrutura="mio"):
    patient_id = os.path.basename(patient_path)
    pred_files = sorted([
        f for f in os.listdir(patient_path)
        if f.endswith(".nii.gz") and f.startswith(f"aligned_{patient_id}_frame_")
    ])

    if not pred_files:
        print(f"⚠️ Nenhum frame encontrado para {patient_id}")
        return

    pred_frames = []
    affine = None
    header = None

    for f in pred_files:
        full_path = os.path.join(patient_path, f)
        nii = nib.load(full_path)
        data = nii.get_fdata()
        pred_frames.append(data)

        if affine is None:
            affine = nii.affine
            header = nii.header.copy()

    pred_4d = np.stack(pred_frames, axis=3)
    output_path = os.path.join(output_dir, f"pred_mask_{estrutura}_{patient_id}_4d.nii.gz")
    nib.save(nib.Nifti1Image(pred_4d, affine, header), output_path)
    print(f"✅ Volume 4D salvo: {output_path}")

def merge_all_patients(base_dir, output_dir, estrutura="mio"):
    os.makedirs(output_dir, exist_ok=True)
    for patient_id in sorted(os.listdir(base_dir)):
        patient_path = os.path.join(base_dir, patient_id)
        if os.path.isdir(patient_path):
            print(f"🔄 Processando {patient_id}...")
            merge_patient_frames_to_4d(patient_path, output_dir, estrutura)

if __name__ == "__main__":
    # Diretório base onde estão as pastas dos pacientes
    BASE_DIR = os.path.join(os.getcwd(), "frames_pred_aligned")
    OUTPUT_DIR = os.path.join(os.getcwd(), "volumes_4d_pred")
    estrutura = "mio"

    print(f"📁 Procurando predições 3D em subpastas de: {BASE_DIR}")
    print(f"📝 Volumes 4D serão salvos em: {OUTPUT_DIR}")
    print(f"🏷️ Estrutura esperada: {estrutura}")
    print("🔍 Esperando arquivos com padrão: aligned_patientXXX_frame_XXX.nii.gz")

    merge_all_patients(BASE_DIR, OUTPUT_DIR, estrutura=estrutura)