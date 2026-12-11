"""CASIA-SURF CeFA single-modal IR dataset & physics-inspired 6-attack synthesis."""

from __future__ import annotations

import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

ATTACK_CATEGORIES = (
    "real",
    "print_flat",
    "print_curved",
    "replay_screen",
    "cutout_mask",
    "partial_occlusion",
    "mask_3d",
)

# 协议与路径都无法判定攻击类别时使用，避免把未知攻击误标为某一已知物理类型
UNKNOWN_ATTACK = "unknown"


@dataclass
class CeFASample:
    ir_path: str
    label: int  # Internal convention: 0 = Real, 1 = Spoof
    attack_type: str = "real"


def infer_attack_type(
    path_str: str, label: int, explicit_type: Optional[str] = None
) -> str:
    """Infer standardized attack category from metadata or file path.

    未命中任何已知关键词时返回 ``UNKNOWN_ATTACK``，而不是猜测成某一攻击类型。
    """
    if label == 0:
        return "real"
    if explicit_type:
        low = explicit_type.strip().lower()
        for cat in ATTACK_CATEGORIES:
            if cat in low:
                return cat

    # 匹配文件名及其上溯 3 级目录：既覆盖受试者目录层级上的类型编码，
    # 又排除绝对路径前缀中的无关词（如 macOS 临时目录 /var/folders 中的 "fold"）
    p = "/".join(path_str.replace("\\", "/").lower().split("/")[-4:])
    if any(k in p for k in ("cutout", "hole", "hollow", "dig")):
        return "cutout_mask"
    if any(k in p for k in ("partial", "half", "occlu", "splice", "sunglass")):
        return "partial_occlusion"
    if any(k in p for k in ("3d", "mask", "resin", "silicone", "plaster", "latex")):
        return "mask_3d"
    if any(
        k in p
        for k in ("replay", "screen", "video", "pad", "phone", "display", "lcd", "oled")
    ):
        return "replay_screen"
    if any(k in p for k in ("curve", "curved", "bend", "fold", "wrap", "warp")):
        return "print_curved"
    if any(k in p for k in ("print", "paper", "photo", "a4")):
        return "print_flat"
    return UNKNOWN_ATTACK


def _resolve_ir_path(root_dir: Path, raw_token: str) -> Optional[Path]:
    """Resolve an IR image path from a CeFA protocol token or sample folder."""
    candidate = root_dir / raw_token
    if candidate.is_file():
        return candidate

    token_norm = raw_token.replace("\\", "/")
    alt_candidates: List[Path] = []
    for src_mod in (
        "/profile/",
        "/rgb/",
        "/color/",
        "/depth/",
        "_rgb",
        "_color",
        "_depth",
    ):
        if src_mod in token_norm:
            rep = "_ir" if src_mod.startswith("_") else "/ir/"
            alt_candidates.append(root_dir / token_norm.replace(src_mod, rep))

    for prefix in ("profile/", "rgb/", "color/", "depth/"):
        if token_norm.startswith(prefix):
            alt_candidates.append(root_dir / ("ir/" + token_norm[len(prefix) :]))

    for suffix in ("/profile", "/rgb", "/color", "/depth"):
        if token_norm.endswith(suffix):
            alt_candidates.append(root_dir / (token_norm[: -len(suffix)] + "/ir"))

    for alt in alt_candidates:
        if alt.is_file():
            return alt
        if alt.is_dir():
            for sub in ("ir.jpg", "ir.png", "ir.bmp"):
                if (alt / sub).is_file():
                    return alt / sub
            imgs = sorted(
                p
                for p in alt.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
            )
            if imgs:
                return imgs[0]

    if candidate.is_dir():
        for sub in ("ir.jpg", "ir.png", "ir.bmp"):
            if (candidate / sub).is_file():
                return candidate / sub
        ir_dir = candidate / "ir"
        if ir_dir.is_dir():
            imgs = sorted(
                p
                for p in ir_dir.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
            )
            if imgs:
                return imgs[0]
    return None


def load_cefa_protocol(
    root_dir: str,
    protocol_file: Optional[str] = None,
    cefa_label_mode: str = "cefa",
) -> List[CeFASample]:
    """Load CASIA-SURF CeFA samples from protocol txt/csv or directory tree.

    Args:
        root_dir: Root directory containing CeFA images.
        protocol_file: Path to protocol `.txt` or `.csv`. If None, scans subdirectories.
        cefa_label_mode:
            - "cefa": raw `1 = Real, 0 = Spoof` -> converted to `0 = Real, 1 = Spoof`.
            - "repo": raw `0 = Real, 1 = Spoof` -> kept as `0 = Real, 1 = Spoof`.
    """
    if cefa_label_mode not in ("cefa", "repo"):
        raise ValueError(f"Unsupported cefa_label_mode: {cefa_label_mode!r}")

    root = Path(root_dir)
    samples: List[CeFASample] = []

    if protocol_file is not None and os.path.isfile(protocol_file):
        with open(protocol_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.replace(",", " ").split()
                if len(parts) < 2:
                    continue

                explicit_atk: Optional[str] = None
                if parts[-1].lstrip("-").isdigit():
                    raw_label = int(parts[-1])
                    path_tokens = parts[:-1]
                elif len(parts) >= 3 and parts[-2].lstrip("-").isdigit():
                    raw_label = int(parts[-2])
                    explicit_atk = parts[-1]
                    path_tokens = parts[:-2]
                else:
                    continue

                if cefa_label_mode == "cefa":
                    label = 0 if raw_label == 1 else 1
                else:
                    label = 0 if raw_label == 0 else 1

                ir_path: Optional[Path] = None
                for tok in reversed(path_tokens):
                    if "ir" in tok.lower():
                        ir_path = _resolve_ir_path(root, tok)
                        if ir_path is not None:
                            break
                if ir_path is None:
                    for tok in reversed(path_tokens):
                        ir_path = _resolve_ir_path(root, tok)
                        if ir_path is not None:
                            break

                if ir_path is None:
                    continue

                atk = infer_attack_type(str(ir_path), label, explicit_atk)
                samples.append(CeFASample(str(ir_path), label, atk))
        return samples

    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in img_exts:
            continue
        rel = str(p.relative_to(root)).lower()
        if any(m in rel for m in ("/profile/", "/rgb/", "/depth/")) and "/ir/" not in rel:
            continue
        tokens = set(re.split(r"[/\\_\-.]+", rel))
        is_real = bool(
            tokens & {"real", "live", "living", "bonafide", "bona_fide"}
        ) or ("bona_fide" in rel)
        label = 0 if is_real else 1
        atk = infer_attack_type(rel, label)
        samples.append(CeFASample(str(p), label, atk))
    return samples


def read_ir_grayscale(path: str) -> np.ndarray:
    """Read an IR image robustly as uint8 2D grayscale array (8-bit or 16-bit)."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Failed to read IR image: {path}")
    if img.dtype == np.uint16:
        max_val = max(float(img.max()), 1.0)
        img = np.clip((img.astype(np.float32) / max_val) * 255.0, 0, 255).astype(
            np.uint8
        )
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def generate_ir_ft(
    ir_gray: np.ndarray, fourier_size: Tuple[int, int] = (16, 16)
) -> np.ndarray:
    """Compute normalized 2D-FFT log-magnitude spectrum in [0, 1]."""
    f = np.fft.fft2(ir_gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    fimg = np.log(np.abs(fshift) + 1.0)
    f_min = float(fimg.min())
    f_max = float(fimg.max())
    fimg = (fimg - f_min + 1e-6) / (f_max - f_min + 1e-6)
    fimg = cv2.resize(fimg, fourier_size, interpolation=cv2.INTER_AREA)
    return np.clip(fimg, 0.0, 1.0).astype(np.float32)


class IRSpoofAugmentor:
    """Physics-inspired IR augmentation & online attack synthesis for all 6 attack types."""

    def __init__(
        self,
        input_size: int = 128,
        mask_size: int = 16,
        p_cutout: float = 0.25,
        p_partial: float = 0.25,
        p_replay_glare: float = 0.30,
        p_curved_shade: float = 0.25,
        p_print_artifacts: float = 0.60,
        p_mask3d_artifacts: float = 0.60,
        p_ir_illum: float = 0.70,
    ) -> None:
        self.input_size = input_size
        self.mask_size = mask_size
        self.p_cutout = p_cutout
        self.p_partial = p_partial
        self.p_replay_glare = p_replay_glare
        self.p_curved_shade = p_curved_shade
        self.p_print_artifacts = p_print_artifacts
        self.p_mask3d_artifacts = p_mask3d_artifacts
        self.p_ir_illum = p_ir_illum

    def _feather_blend(
        self, base: np.ndarray, overlay: np.ndarray, binary_mask: np.ndarray
    ) -> np.ndarray:
        soft = cv2.GaussianBlur(binary_mask.astype(np.float32), (5, 5), 1.5)
        soft = np.clip(soft, 0.0, 1.0)
        blended = (
            base.astype(np.float32) * (1.0 - soft) + overlay.astype(np.float32) * soft
        )
        return np.clip(blended, 0, 255).astype(np.uint8)

    def synthesize_cutout_mask(
        self,
        spoof_img: np.ndarray,
        real_img: np.ndarray,
        py_rng: Any = random,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Synthesize an eye/mouth cutout mask attack exposing real IR skin."""
        h, w = spoof_img.shape[:2]
        cut_mask = np.zeros((h, w), dtype=np.float32)
        mode = py_rng.choice(["eyes", "mouth", "eyes_and_mouth"])

        if mode in ("eyes", "eyes_and_mouth"):
            ey = int(h * py_rng.uniform(0.32, 0.42))
            rx = int(w * py_rng.uniform(0.11, 0.16))
            ry = int(h * py_rng.uniform(0.06, 0.09))
            cv2.ellipse(cut_mask, (int(w * 0.33), ey), (rx, ry), 0, 0, 360, 1.0, -1)
            cv2.ellipse(cut_mask, (int(w * 0.67), ey), (rx, ry), 0, 0, 360, 1.0, -1)

        if mode in ("mouth", "eyes_and_mouth"):
            my = int(h * py_rng.uniform(0.68, 0.78))
            mrx = int(w * py_rng.uniform(0.14, 0.22))
            mry = int(h * py_rng.uniform(0.07, 0.11))
            cv2.ellipse(cut_mask, (int(w * 0.50), my), (mrx, mry), 0, 0, 360, 1.0, -1)

        out_img = self._feather_blend(spoof_img, real_img, cut_mask)
        pix_mask = cv2.resize(
            cut_mask, (self.mask_size, self.mask_size), interpolation=cv2.INTER_AREA
        )
        return out_img, np.clip(pix_mask, 0.0, 1.0).astype(np.float32)

    def synthesize_partial_occlusion(
        self,
        spoof_img: np.ndarray,
        real_img: np.ndarray,
        py_rng: Any = random,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Synthesize half-face splice or sunglasses/mask-covered partial attack."""
        h, w = spoof_img.shape[:2]
        variant = py_rng.choice(
            ["lower_spoof", "upper_spoof", "left_spoof", "sunglass_mask"]
        )

        if variant == "lower_spoof":
            split_y = int(h * py_rng.uniform(0.45, 0.62))
            real_region = np.zeros((h, w), dtype=np.float32)
            real_region[:split_y, :] = 1.0
            out_img = self._feather_blend(spoof_img, real_img, real_region)
        elif variant == "upper_spoof":
            split_y = int(h * py_rng.uniform(0.40, 0.56))
            real_region = np.zeros((h, w), dtype=np.float32)
            real_region[split_y:, :] = 1.0
            out_img = self._feather_blend(spoof_img, real_img, real_region)
        elif variant == "left_spoof":
            split_x = int(w * py_rng.uniform(0.42, 0.58))
            real_region = np.zeros((h, w), dtype=np.float32)
            real_region[:, split_x:] = 1.0
            out_img = self._feather_blend(spoof_img, real_img, real_region)
        else:
            out_img = spoof_img.copy()
            real_region = np.zeros((h, w), dtype=np.float32)
            if py_rng.random() < 0.5:
                y1, y2 = int(h * 0.26), int(h * 0.45)
                x1, x2 = int(w * 0.15), int(w * 0.85)
                out_img[y1:y2, x1:x2] = py_rng.randint(10, 45)
            else:
                y1, y2 = int(h * 0.56), int(h * 0.92)
                x1, x2 = int(w * 0.16), int(w * 0.84)
                out_img[y1:y2, x1:x2] = py_rng.randint(150, 230)

        pix_mask = cv2.resize(
            real_region, (self.mask_size, self.mask_size), interpolation=cv2.INTER_AREA
        )
        return out_img, np.clip(pix_mask, 0.0, 1.0).astype(np.float32)

    def apply_replay_screen_artifacts(
        self, img: np.ndarray, py_rng: Any = random
    ) -> np.ndarray:
        """Simulate IR screen contrast drop + specular LED glare blobs + grid moire."""
        h, w = img.shape[:2]
        out = img.astype(np.float32)
        out = out * py_rng.uniform(0.45, 0.85) + py_rng.uniform(0.0, 15.0)

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        for _ in range(py_rng.randint(1, 2)):
            cx = py_rng.uniform(0.15 * w, 0.85 * w)
            cy = py_rng.uniform(0.15 * h, 0.85 * h)
            sx = py_rng.uniform(0.08 * w, 0.22 * w)
            sy = py_rng.uniform(0.06 * h, 0.18 * h)
            amp = py_rng.uniform(60.0, 160.0)
            blob = amp * np.exp(
                -(((xx - cx) ** 2) / (2 * sx**2) + ((yy - cy) ** 2) / (2 * sy**2))
            )
            out += blob

        freq = py_rng.uniform(0.35, 0.75)
        phase = py_rng.uniform(0, 2 * np.pi)
        out += 6.0 * np.sin(xx * freq + phase) * np.cos(yy * freq)
        return np.clip(out, 0, 255).astype(np.uint8)

    def apply_curved_paper_shading(
        self, img: np.ndarray, py_rng: Any = random
    ) -> np.ndarray:
        """Simulate cylindrical / folded paper IR reflectance gradient."""
        h, w = img.shape[:2]
        x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        y = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        angle = py_rng.uniform(0.0, np.pi)
        coord = x * np.cos(angle) + y * np.sin(angle)
        shade = 1.0 + py_rng.uniform(0.15, 0.35) * np.cos(
            coord * np.pi * py_rng.uniform(0.8, 1.5)
        )
        return np.clip(img.astype(np.float32) * shade, 0, 255).astype(np.uint8)

    def apply_ir_illumination_jitter(
        self,
        img: np.ndarray,
        py_rng: Any = random,
        np_rng: Any = np.random,
    ) -> np.ndarray:
        """Simulate IR LED distance, sensor noise, and minor defocus."""
        out = img.astype(np.float32) / 255.0
        gamma = py_rng.uniform(0.65, 1.55)
        out = np.power(np.clip(out, 1e-5, 1.0), gamma) * 255.0

        if py_rng.random() < 0.5:
            sigma = py_rng.uniform(1.0, 5.0)
            out += np_rng.normal(0.0, sigma, size=out.shape).astype(np.float32)

        if py_rng.random() < 0.25:
            k = py_rng.choice([3, 5])
            out = cv2.GaussianBlur(out, (k, k), py_rng.uniform(0.4, 1.1))

        return np.clip(out, 0, 255).astype(np.uint8)

    def apply_print_artifacts(
        self, img: np.ndarray, py_rng: Any = random
    ) -> np.ndarray:
        """模拟平面打印：半色调网纹、对比度下降与纸纤维噪声。"""
        h, w = img.shape[:2]
        out = img.astype(np.float32)
        out = 128.0 + (out - 128.0) * py_rng.uniform(0.55, 0.80)

        period = py_rng.uniform(2.0, 4.0)
        phase = py_rng.uniform(0.0, float(np.pi))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        halftone = np.sin(xx * np.pi / period + phase) * np.sin(yy * np.pi / period)
        out += py_rng.uniform(4.0, 10.0) * halftone

        fiber_rng = np.random.RandomState(py_rng.randint(0, 2**31 - 1))
        out += fiber_rng.normal(
            0.0, py_rng.uniform(1.0, 3.0), size=(h, w)
        ).astype(np.float32)
        out = cv2.GaussianBlur(out, (3, 3), py_rng.uniform(0.5, 1.0))
        return np.clip(out, 0, 255).astype(np.uint8)

    def apply_3d_mask_artifacts(
        self, img: np.ndarray, py_rng: Any = random
    ) -> np.ndarray:
        """模拟低成本 3D 面具：次表面散射造成的高频缺失、曲率阴影与反射率偏移。"""
        h, w = img.shape[:2]
        out = img.astype(np.float32) * py_rng.uniform(0.75, 0.95)
        out += py_rng.uniform(-8.0, 18.0)
        out = cv2.GaussianBlur(out, (0, 0), py_rng.uniform(1.2, 2.6))

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = w * py_rng.uniform(0.38, 0.62)
        cy = h * py_rng.uniform(0.38, 0.62)
        radius = max(h, w) * py_rng.uniform(0.55, 0.90)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / radius
        shade = 1.0 + py_rng.uniform(0.12, 0.28) * (1.0 - np.clip(dist, 0.0, 1.0) ** 2)
        return np.clip(out * shade, 0, 255).astype(np.uint8)

    def _resolve_donor(
        self,
        paired_real_img: Union[None, np.ndarray, Callable[[], Optional[np.ndarray]]],
    ) -> Optional[np.ndarray]:
        donor_img = paired_real_img() if callable(paired_real_img) else paired_real_img
        if donor_img is None:
            return None
        return cv2.resize(
            donor_img, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA
        )

    def __call__(
        self,
        ir_img: np.ndarray,
        label: int,
        attack_type: str,
        paired_real_img: Union[
            None, np.ndarray, Callable[[], Optional[np.ndarray]]
        ] = None,
        is_train: bool = True,
        stress_eval: bool = False,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int, str]:
        img = cv2.resize(
            ir_img, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA
        )

        if not is_train and not stress_eval:
            fill_val = 1.0 if label == 0 else 0.0
            pix_mask = np.full(
                (self.mask_size, self.mask_size), fill_val, dtype=np.float32
            )
            return img, pix_mask, label, attack_type

        py_rng: Any = random.Random(seed) if seed is not None else random
        np_rng: Any = np.random.RandomState(seed) if seed is not None else np.random

        if stress_eval and not is_train:
            if label == 0:
                if py_rng.random() < self.p_ir_illum:
                    img = self.apply_ir_illumination_jitter(img, py_rng=py_rng, np_rng=np_rng)
                pix_mask = np.ones((self.mask_size, self.mask_size), dtype=np.float32)
                return img, pix_mask, 0, "real"

            atk = attack_type
            donor = (
                self._resolve_donor(paired_real_img)
                if atk in ("cutout_mask", "partial_occlusion")
                else None
            )
            if atk == "cutout_mask" and donor is not None:
                img, pix_mask = self.synthesize_cutout_mask(img, donor, py_rng=py_rng)
            elif atk == "partial_occlusion" and donor is not None:
                img, pix_mask = self.synthesize_partial_occlusion(
                    img, donor, py_rng=py_rng
                )
            else:
                pix_mask = np.zeros((self.mask_size, self.mask_size), dtype=np.float32)
                if atk == "replay_screen":
                    img = self.apply_replay_screen_artifacts(img, py_rng=py_rng)
                elif atk == "print_curved":
                    img = self.apply_curved_paper_shading(img, py_rng=py_rng)

            if py_rng.random() < self.p_ir_illum:
                img = self.apply_ir_illumination_jitter(img, py_rng=py_rng, np_rng=np_rng)
            return img, pix_mask, 1, atk

        if py_rng.random() < 0.5:
            img = cv2.flip(img, 1)

        if label == 0:
            if py_rng.random() < self.p_ir_illum:
                img = self.apply_ir_illumination_jitter(img, py_rng=py_rng, np_rng=np_rng)
            pix_mask = np.ones((self.mask_size, self.mask_size), dtype=np.float32)
            return img, pix_mask, 0, "real"

        r = py_rng.random()
        donor = (
            self._resolve_donor(paired_real_img)
            if r < (self.p_cutout + self.p_partial)
            else None
        )
        # 合成只改变图像内容，返回的攻击类型仍保留样本的真实类型，供分项指标使用
        atk = attack_type
        if donor is not None and r < self.p_cutout:
            if py_rng.random() < 0.5:
                donor = cv2.flip(donor, 1)
            img, pix_mask = self.synthesize_cutout_mask(img, donor, py_rng=py_rng)
        elif donor is not None:
            if py_rng.random() < 0.5:
                donor = cv2.flip(donor, 1)
            img, pix_mask = self.synthesize_partial_occlusion(img, donor, py_rng=py_rng)
        else:
            pix_mask = np.zeros((self.mask_size, self.mask_size), dtype=np.float32)
            if atk == "replay_screen" and py_rng.random() < self.p_replay_glare:
                img = self.apply_replay_screen_artifacts(img, py_rng=py_rng)
            elif atk == "print_curved" and py_rng.random() < self.p_curved_shade:
                img = self.apply_curved_paper_shading(img, py_rng=py_rng)
            elif atk == "print_flat" and py_rng.random() < self.p_print_artifacts:
                img = self.apply_print_artifacts(img, py_rng=py_rng)
            elif atk == "mask_3d" and py_rng.random() < self.p_mask3d_artifacts:
                img = self.apply_3d_mask_artifacts(img, py_rng=py_rng)

        if py_rng.random() < self.p_ir_illum:
            img = self.apply_ir_illumination_jitter(img, py_rng=py_rng, np_rng=np_rng)

        return img, pix_mask, 1, atk


def _prepare_sample_tensors(
    aug_img: np.ndarray,
    pix_mask: np.ndarray,
    label: int,
    atk_type: str,
    mask_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
    ft_target = generate_ir_ft(aug_img, fourier_size=(mask_size, mask_size))
    ir_norm = (aug_img.astype(np.float32) / 255.0 - 0.5) / 0.5
    return (
        torch.from_numpy(ir_norm).unsqueeze(0),
        torch.from_numpy(ft_target).unsqueeze(0),
        torch.from_numpy(pix_mask).unsqueeze(0),
        torch.tensor(label, dtype=torch.long),
        atk_type,
    )


class CASIACeFAIRDataset(Dataset):
    """CASIA-SURF CeFA single-modal IR Dataset for PyTorch."""

    def __init__(
        self,
        samples: Sequence[CeFASample],
        input_size: int = 128,
        mask_size: int = 16,
        is_train: bool = True,
        stress_eval: bool = False,
        seed: int = 42,
        augmentor: Optional[IRSpoofAugmentor] = None,
        reader: Callable[[str], np.ndarray] = read_ir_grayscale,
    ) -> None:
        self.samples = list(samples)
        self.input_size = input_size
        self.mask_size = mask_size
        self.is_train = is_train
        self.stress_eval = stress_eval
        self.seed = seed
        self.reader = reader
        self.augmentor = augmentor or IRSpoofAugmentor(
            input_size=input_size, mask_size=mask_size
        )
        self.real_indices = [i for i, s in enumerate(self.samples) if s.label == 0]
        self._real_by_subject: Dict[str, List[int]] = {}
        for i in self.real_indices:
            self._real_by_subject.setdefault(
                self._subject_key(self.samples[i].ir_path), []
            ).append(i)
        self._epoch = 0

    def __len__(self) -> int:
        return len(self.samples)

    def set_epoch(self, epoch: int) -> None:
        """更新轮次，使训练增强的随机源按 (seed, epoch, idx) 确定化。"""
        self._epoch = int(epoch)

    @staticmethod
    def _subject_key(ir_path: str) -> str:
        """从 <root>/<subject>/<modality>/<file> 结构取受试者目录作为身份键。"""
        parts = Path(ir_path).parts
        return parts[-3] if len(parts) >= 3 else ""

    def _resolve_sample_seed(self, idx: int) -> Optional[int]:
        if self.stress_eval and not self.is_train:
            return self.seed + idx
        if self.is_train:
            return self.seed + idx + self._epoch * 100003
        return None

    def _sample_real_donor(
        self, py_rng: Any = random, subject_key: str = ""
    ) -> Optional[np.ndarray]:
        indices = self._real_by_subject.get(subject_key) or self.real_indices
        if not indices:
            return None
        idx = py_rng.choice(indices)
        try:
            return self.reader(self.samples[idx].ir_path)
        except Exception:
            return None

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        ir_img = self.reader(sample.ir_path)

        sample_seed = self._resolve_sample_seed(idx)
        donor_rng: Any = random.Random(sample_seed) if sample_seed is not None else random
        subject_key = self._subject_key(sample.ir_path)
        donor_loader = (
            (
                lambda: self._sample_real_donor(
                    py_rng=donor_rng, subject_key=subject_key
                )
            )
            if ((self.is_train or self.stress_eval) and sample.label == 1)
            else None
        )
        aug_img, pix_mask, label, atk_type = self.augmentor(
            ir_img,
            label=sample.label,
            attack_type=sample.attack_type,
            paired_real_img=donor_loader,
            is_train=self.is_train,
            stress_eval=self.stress_eval,
            seed=sample_seed,
        )
        return _prepare_sample_tensors(
            aug_img, pix_mask, label, atk_type, self.mask_size
        )


class SyntheticIRCeFADataset(Dataset):
    """Deterministic synthetic IR dataset for dry-run & automated verification."""

    def __init__(
        self,
        num_samples: int = 200,
        input_size: int = 128,
        mask_size: int = 16,
        is_train: bool = True,
        stress_eval: bool = False,
        seed: int = 42,
    ) -> None:
        self.num_samples = num_samples
        self.input_size = input_size
        self.mask_size = mask_size
        self.is_train = is_train
        self.stress_eval = stress_eval
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.augmentor = IRSpoofAugmentor(input_size=input_size, mask_size=mask_size)

        self.images: List[np.ndarray] = []
        self.labels: List[int] = []
        self.attack_types: List[str] = []
        atk_choices = list(ATTACK_CATEGORIES[1:])

        yy, xx = np.mgrid[0:input_size, 0:input_size]
        rad = np.exp(
            -(
                ((xx - input_size / 2) ** 2 + (yy - input_size / 2) ** 2)
                / (2 * (input_size * 0.35) ** 2)
            )
        )

        spoof_idx = 0
        for i in range(num_samples):
            is_real = i % 3 == 0
            base = self.rng.randint(70, 190, (input_size, input_size), dtype=np.uint8)
            if is_real:
                img = np.clip(base * 0.3 + 140 * rad, 0, 255).astype(np.uint8)
                self.labels.append(0)
                self.attack_types.append("real")
            else:
                atk = atk_choices[spoof_idx % len(atk_choices)]
                spoof_idx += 1
                pattern = 25 * np.sin(xx * 0.6)
                img = np.clip(base.astype(np.float32) + pattern, 0, 255).astype(
                    np.uint8
                )
                self.labels.append(1)
                self.attack_types.append(atk)
            self.images.append(img)

        self.real_indices = [i for i, y in enumerate(self.labels) if y == 0]
        self._epoch = 0

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _resolve_sample_seed(self, idx: int) -> Optional[int]:
        if self.stress_eval and not self.is_train:
            return self.seed + idx
        if self.is_train:
            return self.seed + idx + self._epoch * 100003
        return None

    def __getitem__(self, idx: int):
        img = self.images[idx]
        label = self.labels[idx]
        atk = self.attack_types[idx]
        sample_seed = self._resolve_sample_seed(idx)
        donor_rng: Any = random.Random(sample_seed) if sample_seed is not None else random
        donor_loader = (
            (lambda: self.images[donor_rng.choice(self.real_indices)])
            if ((self.is_train or self.stress_eval) and label == 1 and self.real_indices)
            else None
        )
        aug_img, pix_mask, final_label, final_atk = self.augmentor(
            img,
            label=label,
            attack_type=atk,
            paired_real_img=donor_loader,
            is_train=self.is_train,
            stress_eval=self.stress_eval,
            seed=sample_seed,
        )
        return _prepare_sample_tensors(
            aug_img, pix_mask, final_label, final_atk, self.mask_size
        )
