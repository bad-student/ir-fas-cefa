# 设计说明与学术参考

## 1. 架构概览

`IRMiniFASNetCDC` 以轻量级 MiniFASNetV2SE 为主干（`1×128×128` 单通道 IR 输入），并搭配以下组件：
- **Rep-CDC**（`RepCDC2d`）：将强度卷积与中心差分梯度按 $\theta=0.7$ 混合，导出时代数折叠为标准 `nn.Conv2d`（`max_diff < 1e-5`）。
- **FTGenerator**：从 Stage 2 特征（`16×16×128`）重建归一化二维 FFT 对数幅度谱，用于捕获屏幕网格与半色调打印伪影。
- **PixBiSHead**：预测 `16×16` 的空间真/伪图，迫使模型进行局部块级判别，以对抗眼部/嘴部挖孔面具与半脸拼接攻击。

两个辅助头都会在 ONNX 导出前被剪除。

## 2. 标签约定

- CASIA-SURF CeFA 官方协议文件中 `1 = 真实（Real），0 = 攻击（Spoof）`。
- `load_cefa_protocol(..., cefa_label_mode="cefa")` 会把原始标签自动映射为统一的内部约定：
  - `0 = 真实（Bona Fide）` -> `logits[0]`
  - `1 = 攻击（Attack Presentation）` -> `logits[1]`

## 3. 参考文献

1. Liu et al., *CASIA-SURF CeFA: A Benchmark for Multi-modal Cross-Ethnicity Face Anti-spoofing*, **CVPR 2020**.
2. Yu et al., *Searching Central Difference Convolutional Networks for Face Anti-Spoofing (CDCN)*, **CVPR 2020**.
3. George & Marcel, *Deep Pixel-wise Binary Supervision for Face Presentation Attack Detection (DeepPixBiS)*, **CVPR 2019**.
4. Liu et al., *Learning Deep Models for Face Anti-Spoofing: Binary or Auxiliary Supervision*, **ECCV 2018**.
5. Hu et al., *Squeeze-and-Excitation Networks (SENet)*, **CVPR 2018**.
