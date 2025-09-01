import torch
import torch.nn as nn
from monai.networks.nets import SwinUNETR

def build_transformer_3d_model(image_shape=(1, 128, 128, 64), num_classes=1):
    """
    Cria um modelo Swin UNETR com base no MONAI para segmentação 3D.

    Args:
        image_shape: tupla com shape da entrada (C, H, W, D)
        num_classes: número de classes na saída (1 para binário)

    Returns:
        Modelo Swin UNETR pronto para treino
    """
    in_channels = image_shape[0]

    model = SwinUNETR(
        img_size=image_shape[1:],
        in_channels=in_channels,
        out_channels=num_classes,
        feature_size=48,
        use_checkpoint=False
    )

    return model

if __name__ == "__main__":
    # Teste rápido do modelo
    model = build_transformer_3d_model()
    x = torch.randn(1, 1, 128, 128, 64)  # Batch de 1
    y = model(x)
    print("Output shape:", y.shape)  # Esperado: (1, num_classes, H, W, D)
