"""
Wrapper-Modul zum Laden und Ausfuehren der vortrainierten SwinIR-Modelle
(Image Restoration Using Swin Transformer, Liang et al., ICCV 2021).
"""

from pathlib import Path
import torch
import torch.nn.functional as F
from network_swinir import SwinIR


def load_swinir_model(weights_path: str | Path, in_chans: int = 3, device: str = "cpu") -> SwinIR:
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"SwinIR-Modelldatei nicht gefunden: {weights_path}")

    model = SwinIR(
        upscale=1,
        in_chans=in_chans,
        img_size=128,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="",
        resi_connection="1conv",
    )

    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    state_dict = checkpoint.get("params", checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def infer_swinir_tensor(
    model: SwinIR,
    tensor_bchw: torch.Tensor,
    tile: int | None = 256,
    tile_overlap: int = 32,
) -> torch.Tensor:
    """
    Fuehrt die SwinIR-Inferenz auf einem Tensor (1, C, H, W) im Bereich [0, 1] aus.
    Nutzt optional Tiling (Kachelung), um den Speicher- und Rechenbedarf bei grossen Bildern zu begrenzen.
    """
    b, c, h, w = tensor_bchw.shape
    window_size = 8

    with torch.no_grad():
        if tile is None or (h <= tile and w <= tile):
            return model(tensor_bchw).clamp(0.0, 1.0)

        tile = (tile // window_size) * window_size
        stride = tile - tile_overlap
        h_idx_list = list(range(0, max(1, h - tile), stride)) + [max(0, h - tile)]
        w_idx_list = list(range(0, max(1, w - tile), stride)) + [max(0, w - tile)]
        # Duplikate entfernen
        h_idx_list = sorted(set(h_idx_list))
        w_idx_list = sorted(set(w_idx_list))

        E = torch.zeros(b, c, h, w, dtype=tensor_bchw.dtype, device=tensor_bchw.device)
        W_acc = torch.zeros_like(E)

        for h_idx in h_idx_list:
            for w_idx in w_idx_list:
                h_end = min(h_idx + tile, h)
                w_end = min(w_idx + tile, w)
                in_patch = tensor_bchw[:, :, h_idx:h_end, w_idx:w_end]
                out_patch = model(in_patch)
                E[:, :, h_idx:h_end, w_idx:w_end] += out_patch
                W_acc[:, :, h_idx:h_end, w_idx:w_end] += 1.0

        return (E / W_acc).clamp(0.0, 1.0)
