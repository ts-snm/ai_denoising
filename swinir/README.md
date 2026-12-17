# SwinIR Bildentrauschung

Implementiert **SwinIR** (*Image Restoration Using Swin Transformer*) nach Jingyun Liang et al. (ICCV 2021).

## Enthaltene Dateien

- `network_swinir.py`: SwinIR-Transformer-Architektur in PyTorch (ohne externe `timm`-Abhängigkeit).
- `swinir.py`: Modell-Loader (`load_swinir_model`) und Tiling-Inferenz (`infer_swinir_tensor`).
- `denoise.py`: CLI-Skript (wählt je nach Bild automatisch Graustufen- oder Farbmodell).
- `models/`: Zielordner für die Gewichte (vor erster Nutzung `python3 download_swinir_models.py` ausführen):
  - `004_grayDN_DFWB_s128w8_SwinIR-M_noise25.pth`
  - `005_colorDN_DFWB_s128w8_SwinIR-M_noise25.pth`

## Beispiel

```bash
python3 download_swinir_models.py
python3 swinir/denoise.py --input-dir ./eingabe --output-dir ./ausgabe_swinir --format bmp
```
