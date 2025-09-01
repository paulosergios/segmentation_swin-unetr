import os
import nibabel as nib

# === CONFIGURAÇÕES ===
# Caminho absoluto ou relativo correto para a sua pasta "testing"
BASE_DIR = os.path.join(os.getcwd(), "Dataset", "database", "testing")
# Ou, se preferir um literal relativo:
# BASE_DIR = "./Dataset/database/testing"

OUTPUT_FRAMES_DIR = "./frames_split"
os.makedirs(OUTPUT_FRAMES_DIR, exist_ok=True)

# Verifique qual é o cwd
print("📂 CWD:", os.getcwd())
print("🔍 Testando existência de BASE_DIR:", BASE_DIR, os.path.exists(BASE_DIR))

# === Loop por cada paciente ===
for patient_num in range(101, 151):
    patient_id = f"patient{patient_num}"
    input_4d_path = os.path.join(BASE_DIR, patient_id, f"{patient_id}_4d.nii.gz")

    if not os.path.isfile(input_4d_path):
        print(f"⚠️ Arquivo não encontrado: {input_4d_path}")
        continue

    patient_out_dir = os.path.join(OUTPUT_FRAMES_DIR, patient_id)
    os.makedirs(patient_out_dir, exist_ok=True)

    nii_4d = nib.load(input_4d_path)
    data_4d = nii_4d.get_fdata()  # (X, Y, Z, T)
    affine = nii_4d.affine
    header = nii_4d.header.copy()
    num_frames = data_4d.shape[3]

    print(f"\n📥 [{patient_id}] Volume 4D: {data_4d.shape} (X, Y, Z, T)")
    print(f"🎞️ Salvando {num_frames} frames em: {patient_out_dir}")

    for t in range(num_frames):
        frame = data_4d[..., t]
        out_path = os.path.join(patient_out_dir, f"{patient_id}_frame_{t:03d}.nii.gz")
        nib.save(nib.Nifti1Image(frame, affine, header), out_path)
        print(f"✅ Frame {t:03d} salvo: {out_path}")

print("\n✅ Processo de split concluído para todos os pacientes.")
