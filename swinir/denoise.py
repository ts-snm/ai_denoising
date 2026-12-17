#!/usr/bin/env python3
"""
Entrauscht Graustufen- oder Farbbilder mithilfe des vortrainierten SwinIR-Modells
(Liang et al., ICCV 2021 - Image Restoration Using Swin Transformer).
Waehlt automatisch das Graustufen-Modell (1 Kanal) oder Farbmodell (3 Kanaele).
"""

import argparse
import os
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch

CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent
sys.path.insert(0, str(CURRENT_DIR))

from swinir import infer_swinir_tensor, load_swinir_model

DEFAULT_GRAY_MODEL = CURRENT_DIR / "models" / "004_grayDN_DFWB_s128w8_SwinIR-M_noise25.pth"
DEFAULT_COLOR_MODEL = CURRENT_DIR / "models" / "005_colorDN_DFWB_s128w8_SwinIR-M_noise25.pth"
SUPPORTED_EXTENSIONS = {".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg"}


def collect_image_files(input_dir: Path) -> list[Path]:
    """Sammelt unterstuetzte Bilddateien im Eingabeverzeichnis, sortiert nach Dateiname."""
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Bilder mit SwinIR entrauschen.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Eingabeverzeichnis mit Bildern")
    parser.add_argument("--output-dir", type=Path, required=True, help="Ausgabeverzeichnis fuer entrauschte Bilder")
    parser.add_argument("--model-gray", type=Path, default=DEFAULT_GRAY_MODEL, help="Pfad zum Graustufen-SwinIR-Modell")
    parser.add_argument("--model-color", type=Path, default=DEFAULT_COLOR_MODEL, help="Pfad zum Farb-SwinIR-Modell")
    parser.add_argument(
        "--tile",
        type=int,
        default=0,
        help="Kachelgroesse fuer grosse Bilder (0 = direkt ohne Tiling; z. B. 256 bei RAM/VRAM-Knappheit)",
    )
    parser.add_argument("--format", choices=["bmp", "png", "tiff"], default="bmp", help="Ausgabeformat (Standard: bmp)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Inferenz-Device (cpu/cuda)")
    parser.add_argument("--overwrite", action="store_true", help="Bereits vorhandene Ausgabedateien ueberschreiben")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        print(f"Fehler: Eingabeordner '{args.input_dir}' existiert nicht.", file=sys.stderr)
        sys.exit(1)

    files = collect_image_files(args.input_dir)
    if not files:
        print(f"Keine passenden Bilder in '{args.input_dir}' gefunden.", file=sys.stderr)
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tile_sz = args.tile if args.tile > 0 else None
    models_cache: dict[str, torch.nn.Module] = {}

    def get_model(is_color: bool) -> torch.nn.Module:
        key = "color" if is_color else "gray"
        if key not in models_cache:
            m_path = args.model_color if is_color else args.model_gray
            if not m_path.is_file():
                print(
                    f"Fehler: SwinIR-Modelldatei '{m_path}' nicht gefunden.\n"
                    f"Bitte zuerst die SwinIR-Gewichte herunterladen:\n"
                    f"  python3 {REPO_ROOT / 'download_swinir_models.py'}",
                    file=sys.stderr,
                )
                sys.exit(1)
            in_ch = 3 if is_color else 1
            print(f"Lade SwinIR-{key.upper()}-Modell aus: {m_path} auf '{args.device}'...", flush=True)
            models_cache[key] = load_swinir_model(m_path, in_chans=in_ch, device=args.device)
        return models_cache[key]

    print(f"Entrausche {len(files)} Bilder nach '{args.output_dir}' (Format: .{args.format})...\n", flush=True)
    t_start = time.time()
    processed = 0
    for idx, file_path in enumerate(files, start=1):
        out_filename = f"{file_path.stem}.{args.format}"
        out_path = args.output_dir / out_filename
        if not args.overwrite and out_path.exists() and out_path.stat().st_size > 0:
            continue

        t0 = time.time()
        with Image.open(file_path) as img:
            is_color = img.mode in ("RGB", "RGBA", "P") and img.mode not in ("L", "1")
            model = get_model(is_color)
            if is_color:
                arr = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
                tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(args.device)
                out_tensor = infer_swinir_tensor(model, tensor, tile=tile_sz, tile_overlap=16)
                out_arr = out_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
                out_uint8 = (out_arr * 255.0).round().astype(np.uint8)
                denoised_img = Image.fromarray(out_uint8, mode="RGB")
            else:
                arr = np.array(img.convert("L"), dtype=np.float32) / 255.0
                tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(args.device)
                out_tensor = infer_swinir_tensor(model, tensor, tile=tile_sz, tile_overlap=16)
                out_arr = out_tensor.squeeze(0).squeeze(0).cpu().numpy()
                out_uint8 = (out_arr * 255.0).round().astype(np.uint8)
                denoised_img = Image.fromarray(out_uint8, mode="L")

        tmp_path = out_path.with_suffix(".tmp")
        denoised_img.save(tmp_path, format=args.format.upper())
        os.replace(tmp_path, out_path)
        processed += 1
        dt = time.time() - t0
        print(f"  [{idx:3d}/{len(files)}] {file_path.name} -> {out_filename} ({dt:.2f} s/Bild)", flush=True)

    total_time = time.time() - t_start
    print(f"\nFertig! {processed} Bilder neu verarbeitet ({len(files)} gesamt) in {total_time:.1f} s.")
    print(f"Entrauschte Bilder liegen in: {args.output_dir}")


if __name__ == "__main__":
    main()
