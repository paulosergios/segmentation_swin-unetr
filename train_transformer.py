import os
import torch
import nibabel as nib
import numpy as np
from monai.data import Dataset, DataLoader
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, NormalizeIntensityd,
    Spacingd, Orientationd, RandFlipd, RandRotate90d, ToTensord
)
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from model_transformer import build_transformer_3d_model
import time

# Caminhos
DATA_DIR = os.path.join(os.path.dirname(__file__), "training")

# Hiperparâmetros
EPOCHS = 50
LR = 1e-4
BATCH_SIZE = 1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Função utilitária para carregar os pares de imagem/máscara
def load_patient_paths(data_dir):
    patients = []
    for root, _, files in os.walk(data_dir):
        for filename in files:
            if filename.endswith("_frame01.nii.gz") and not filename.endswith("_gt.nii.gz"):
                base = filename.replace("_frame01.nii.gz", "")
                image_path = os.path.join(root, filename)
                mask_path = os.path.join(root, f"{base}_frame01_gt.nii.gz")
                if os.path.exists(mask_path):
                    patients.append({"image": image_path, "label": mask_path})
    return patients

# Transforms
from monai.transforms import DivisiblePadd

train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    NormalizeIntensityd(keys="image"),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
    RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
    DivisiblePadd(keys=["image", "label"], k=32),
    ToTensord(keys=["image", "label"]),
])

# Dataset/DataLoader
data_dicts = load_patient_paths(DATA_DIR)
dataset = Dataset(data=data_dicts, transform=train_transforms)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# Modelo
model = build_transformer_3d_model(num_classes=1).to(DEVICE)
loss_function = DiceCELoss(sigmoid=True)
optimizer = AdamW(model.parameters(), lr=LR)
metric = DiceMetric(include_background=False, reduction="mean")

# Treinamento
writer = SummaryWriter()
model.train()
for epoch in range(EPOCHS):
    start_time = time.time()
    epoch_loss = 0
    dice_scores = []
    for batch_data in dataloader:
        classe_alvo = 2  # VD
        inputs = batch_data["image"].to(DEVICE)
        labels = batch_data["label"].to(DEVICE)
        labels = (labels == classe_alvo).float()

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

        # Calcular métrica Dice para o batch
        pred = torch.sigmoid(outputs) > 0.5
        metric(y_pred=pred, y=labels)

    # Epoch médio
    dice_epoch = metric.aggregate().item()
    metric.reset()
    epoch_loss /= len(dataloader)
    epoch_time = time.time() - start_time
    print(f"Epoch {epoch+1}/{EPOCHS} — Loss: {epoch_loss:.4f} — Dice: {dice_epoch:.4f} - Time: {epoch_time:.2f}s")
    writer.add_scalar("Loss/train", epoch_loss, epoch)
    writer.add_scalar("Dice/train", dice_epoch, epoch)

    # Salva modelo
    if epoch == 0 or dice_epoch > best_dice:
        best_dice = dice_epoch
        torch.save(model.state_dict(), "best_transformer3d_model_mio.pth")
        print(f"📦 Novo melhor modelo salvo (Dice: {dice_epoch:.4f})")

writer.close()
print("✔️ Treinamento finalizado.")
