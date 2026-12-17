# MPRNet Bildentrauschung

Implementiert **MPRNet** (*Multi-Stage Progressive Image Restoration*) nach Syed Waqas Zamir et al. (CVPR 2021).

## Enthaltene Dateien

- `mprnet_arch.py`: 3-stufige Encoder-Decoder- + Original-Resolution-Architektur in PyTorch.
- `mprnet.py`: Modell-Loader (`load_mprnet_model`) und Padding-Wrapper (`infer_mprnet_tensor`).
- `denoise.py`: CLI-Skript für Graustufen- und Farbbilder.
- `models/model_denoising.pth`: Vortrainiertes Gewicht für Real Image Denoising.

## Beispiel

```bash
python3 mprnet/denoise.py --input-dir ./eingabe --output-dir ./ausgabe_mprnet --format bmp
```
