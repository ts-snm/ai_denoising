import torch
import torch.nn as nn
from pathlib import Path


class DnCNN(nn.Module):
    """
    Denoising Convolutional Neural Network (DnCNN)
    nach Kai Zhang et al. (2017):
    "Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising"
    """

    def __init__(self, in_nc: int = 1, out_nc: int = 1, nc: int = 64, nb: int = 17):
        super().__init__()
        self.nb = nb
        layers = [
            nn.Conv2d(in_nc, nc, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        ]
        for _ in range(nb - 2):
            layers.append(nn.Conv2d(nc, nc, kernel_size=3, padding=1, bias=True))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(nc, out_nc, kernel_size=3, padding=1, bias=True))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual Learning: Das Netz lernt das Rauschen n(x),
        # das saubere Bild ergibt sich durch Subtraktion: x - n(x)
        noise = self.model(x)
        return x - noise


def load_dncnn_model(weights_path: str | Path, device: str = "cpu") -> DnCNN:
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"Modelldatei nicht gefunden: {weights_path}")

    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    # Layeranzahl ermitteln
    max_idx = max(int(k.split(".")[1]) for k in state_dict.keys() if k.startswith("model."))
    # Da Conv + ReLU abwechseln, gilt: nb = (max_idx // 2) + 1
    nb = (max_idx // 2) + 1

    model = DnCNN(in_nc=1, out_nc=1, nc=64, nb=nb)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
