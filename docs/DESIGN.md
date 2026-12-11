# Design & Academic References

## 1. Architecture Summary

`IRMiniFASNetCDC` pairs a lightweight MiniFASNetV2SE backbone (`1×128×128` single-channel IR input) with:
- **Rep-CDC** (`RepCDC2d`): blends intensity convolution with central difference gradients ($\theta=0.7$), algebraically folded into standard `nn.Conv2d` at export time (`max_diff < 1e-5`).
- **FTGenerator**: reconstructs normalized 2D-FFT log-magnitude spectra from Stage 2 (`16×16×128`), catching screen grid and halftone print artifacts.
- **PixBiSHead**: predicts a `16×16` spatial real/spoof map, forcing local patch discrimination against eye/mouth cutout masks and half-face splice attacks.

Both auxiliary heads are pruned before ONNX export.

## 2. Label Convention

- CASIA-SURF CeFA official protocol files use `1 = Real, 0 = Spoof`.
- `load_cefa_protocol(..., cefa_label_mode="cefa")` automatically maps raw labels to the unified internal convention:
  - `0 = Real (Bona Fide)` -> `logits[0]`
  - `1 = Spoof (Attack Presentation)` -> `logits[1]`

## 3. References

1. Liu et al., *CASIA-SURF CeFA: A Benchmark for Multi-modal Cross-Ethnicity Face Anti-spoofing*, **CVPR 2020**.
2. Yu et al., *Searching Central Difference Convolutional Networks for Face Anti-Spoofing (CDCN)*, **CVPR 2020**.
3. George & Marcel, *Deep Pixel-wise Binary Supervision for Face Presentation Attack Detection (DeepPixBiS)*, **CVPR 2019**.
4. Liu et al., *Learning Deep Models for Face Anti-Spoofing: Binary or Auxiliary Supervision*, **ECCV 2018**.
5. Hu et al., *Squeeze-and-Excitation Networks (SENet)*, **CVPR 2018**.
