"""
Wrapper-Modul zum Laden und Ausfuehren des vortrainierten MPRNet-Modells
(Multi-Stage Progressive Image Restoration, Zamir et al., CVPR 2021).
"""

from collections import OrderedDict
from pathlib import Path
import torch
import torch.nn.functional as F
from mprnet_arch import MPRNet


def load_mprnet_model(weights_path: str | Path, device: str = "cpu") -> MPRNet:
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"MPRNet-Modelldatei nicht gefunden: {weights_path}")

    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    state_dict = checkpoint.get("state_dict", checkpoint)

    clean_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith("module.") else k
        clean_state_dict[name] = v

    model = MPRNet(in_c=3, out_c=3)
    model.load_state_dict(clean_state_dict)
    model.to(device)
    model.eval()
    return model


def infer_mprnet_tensor(model: MPRNet, tensor_bchw: torch.Tensor) -> torch.Tensor:
    """
    Fuehrt die MPRNet-Inferenz auf einem Tensor (1, 3, H, W) im Bereich [0, 1] aus.
    Sorgt automatisch fuer Padding auf Vielfache von 8.
    """
    _, _, h, w = tensor_bchw.shape
    factor = 8
    pad_h = (factor - h % factor) % factor
    pad_w = (factor - w % factor) % factor
    if pad_h > 0 or pad_w > 0:
        padded = F.pad(tensor_bchw, (0, pad_w, 0, pad_h), mode="reflect")
    else:
        padded = tensor_bchw

    with torch.no_grad():
        restored = model(padded)[0]

    return restored[:, :, :h, :w].clamp(0.0, 1.0)
