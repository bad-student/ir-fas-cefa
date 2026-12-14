"""CASIA-SURF CeFA single-modal IR dataset & physics-inspired 6-attack synthesis."""

from __future__ import annotations

import os
import random
import re
import warnings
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

# CeFA 官方目录编码（见 CASIA_CeFA/readme.md）：
# 5 段目录：<Race>_<ID>_<AcqDevice>_<Session>_<PAI>
#   PAI: 1=Real, 2=Cloth(布/弯折打印), 3=Pic(平面照片), 4=Screen(视频回放)
# 7 段目录（3D-Mask / Silicone-Mask）：<MaskType>_<ID>_<Dress>_<Glass>_<Dev>_<Session>_<Light>
_CEFA_PAI_TO_ATTACK = {
    "2": "print_curved",
    "3": "print_flat",
    "4": "replay_screen",
}

SURF_ATTACK_DESC: Dict[str, str] = {
    "01_e_s": "眼部挖孔+平面纸",
    "02_e_b": "眼部挖孔+弯曲纸",
    "03_en_s": "眼鼻挖孔+平面纸",
    "04_en_b": "眼鼻挖孔+弯曲纸",
    "05_enm_s": "眼鼻嘴挖孔+平面纸",
    "06_enm_b": "眼鼻嘴挖孔+弯曲纸",
}


@dataclass
class CeFASample:
    ir_path: str
    label: int  # Internal convention: 0 = Real, 1 = Spoof
    attack_type: str = "real"


def _cefa_folder_attack(path_str: str) -> Optional[str]:
    """从 CeFA 样本目录名解析攻击类型。

    支持官方 5 段目录（Race_ID_AcqDevice_Session_PAI）与 7 段 3D/硅胶面具目录。
    从叶向根扫描，未命中时继续向前找。
    """
    for part in reversed(path_str.replace("\\", "/").split("/")):
        tokens = part.split("_")
        if len(tokens) == 5 and all(t.isdigit() for t in tokens):
            atk = _CEFA_PAI_TO_ATTACK.get(tokens[4])
            if atk is not None:
                return atk
        elif len(tokens) == 7 and all(t.isdigit() for t in tokens) and tokens[0] in ("1", "2"):
            return "mask_3d"
    return None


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

    cefa_atk = _cefa_folder_attack(path_str)
    if cefa_atk:
        return cefa_atk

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


_IR_IMAGE_NAMES = ("ir.jpg", "ir.png", "ir.bmp")
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
_NON_IR_MODALITIES = {"profile", "rgb", "color", "depth"}
# 文件名后缀改写正则由模态集合动态构造，保持单一事实来源，避免两处编码漂移
_IR_SUFFIX_RE = re.compile(
    r"_(" + "|".join(re.escape(m) for m in _NON_IR_MODALITIES) + r")$",
    re.IGNORECASE,
)


def _list_images_in_dir(directory: Path) -> List[Path]:
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in _IMAGE_EXTS
    )


def _first_image_in_dir(directory: Path) -> Optional[Path]:
    imgs = _list_images_in_dir(directory)
    return imgs[0] if imgs else None


def _sample_images_in_dir(directory: Path, num_frames: int = 1) -> List[Path]:
    """Deterministically sample up to `num_frames` uniformly spaced frames from a video dir."""
    imgs = _list_images_in_dir(directory)
    if not imgs:
        return []
    if num_frames <= 1 or len(imgs) == 1:
        return [imgs[0]]
    if num_frames >= len(imgs):
        return imgs
    indices = np.linspace(0, len(imgs) - 1, num=num_frames)
    picked: List[Path] = []
    seen: set[int] = set()
    for raw_i in indices:
        idx = int(round(float(raw_i)))
        if idx not in seen:
            seen.add(idx)
            picked.append(imgs[idx])
    return picked


def _as_ir_samples(path: Path, frames_per_video: int = 1) -> List[Path]:
    """Return IR image file(s) for a token path (either a file or a video/sample folder)."""
    if path.is_file():
        return [path]
    if not path.is_dir():
        return []
    if path.name.lower() == "ir":
        return _sample_images_in_dir(path, frames_per_video)
    for name in _IR_IMAGE_NAMES:
        candidate = path / name
        if candidate.is_file():
            return [candidate]
    ir_dir = path / "ir"
    if ir_dir.is_dir():
        return _sample_images_in_dir(ir_dir, frames_per_video)
    return []


def _as_ir_sample(path: Path) -> Optional[Path]:
    """Return the first IR image file for a token path (either a file or a sample folder)."""
    found = _as_ir_samples(path, frames_per_video=1)
    return found[0] if found else None


def _redirect_to_ir(token: str) -> Optional[str]:
    """Rewrite a profile/rgb/color/depth token to its IR counterpart.

    返回 None 表示 token 本身没有非 IR 模态标记，无需改写。
    """
    parts = token.split("/")
    rewritten: List[str] = []
    changed = False
    for idx, part in enumerate(parts):
        low = part.lower()
        if low in _NON_IR_MODALITIES:
            rewritten.append("ir")
            changed = True
            continue
        if idx == len(parts) - 1:
            stem, dot, ext = part.rpartition(".")
            if dot:
                new_stem, n_sub = _IR_SUFFIX_RE.subn("_ir", stem)
                if n_sub:
                    rewritten.append(new_stem + dot + ext)
                    changed = True
                    continue
        rewritten.append(part)
    return "/".join(rewritten) if changed else None


def _strip_dataset_prefix(token: str, root_dir: Path) -> str:
    """Strip leading dataset root folder name (e.g. `CASIA_CeFA/`) if already inside `root_dir`."""
    clean = token.replace("\\", "/").lstrip("/")
    root_name = root_dir.name
    if root_name and clean.startswith(root_name + "/"):
        return clean[len(root_name) + 1 :]
    for prefix in ("CASIA_CeFA/", "CASIA-SURF-CeFA/"):
        if clean.startswith(prefix) and not (root_dir / prefix.rstrip("/")).is_dir():
            return clean[len(prefix) :]
    return clean


def _resolve_ir_paths(
    root_dir: Path, raw_token: str, frames_per_video: int = 1
) -> List[Path]:
    """Resolve IR image path(s) from a CeFA protocol token or sample folder.

    协议 token 指向 profile/rgb/color/depth 时只接受改写后的 IR 文件；
    IR 缺失即返回空列表，绝不回退到可见光或深度图。
    """
    token = _strip_dataset_prefix(raw_token, root_dir)
    ir_token = _redirect_to_ir(token)
    if ir_token is not None:
        return _as_ir_samples(root_dir / ir_token, frames_per_video=frames_per_video)
    return _as_ir_samples(root_dir / token, frames_per_video=frames_per_video)


def _resolve_ir_path(root_dir: Path, raw_token: str) -> Optional[Path]:
    """Resolve a single IR image path from a CeFA protocol token or sample folder."""
    found = _resolve_ir_paths(root_dir, raw_token, frames_per_video=1)
    return found[0] if found else None


_SPLIT_PHASE = {"train": "phase1", "dev": "phase1", "test": "phase2"}


def _resolve_split_root(root: Path, token: str) -> Path:
    """按协议 token 的 train/dev/test 前缀自动定位 phase1/phase2 数据根。

    根目录本身是 phase1/phase2 时保持原样；根目录是数据集总目录时自动切换。
    """
    head = token.replace("\\", "/").split("/", 1)[0].lower()
    phase = _SPLIT_PHASE.get(head)
    if phase is not None:
        candidate = root / phase
        if candidate.is_dir():
            return candidate
    return root


def is_ir_modality_path(path: str) -> bool:
    """判断路径是否属于 IR 模态，供校准图筛选等复用。

    先检查文件名后缀，再从离文件最近的父目录向上扫描模态目录，
    避免祖先目录名恰为 ``ir``（如 ``/data/ir/CASIA-CeFA/.../profile/0001.jpg``）
    时误将非 IR 模态文件放行。
    """
    p = Path(path)
    if _IR_SUFFIX_RE.search(p.stem) is not None:
        return False
    for part in reversed(p.parts[:-1]):
        low = part.lower()
        if low == "ir":
            return True
        if low in _NON_IR_MODALITIES:
            return False
    return True


def _looks_like_cefa_layout(root: Path, max_depth: int = 4) -> bool:
    """检测无协议扫描时的 CeFA 目录布局（样本目录下含 profile 等模态子目录）。"""

    def _scan(directory: Path, depth: int) -> bool:
        try:
            entries = [e for e in os.scandir(directory) if e.is_dir()]
        except OSError:
            return False
        if any(e.name.lower() in _NON_IR_MODALITIES for e in entries):
            return True
        if depth >= max_depth:
            return False
        return any(_scan(Path(e.path), depth + 1) for e in entries)

    return _scan(root, 1)


def _resolve_protocol_label_mode(protocol_file: str, cefa_label_mode: str) -> str:
    if cefa_label_mode != "auto":
        return cefa_label_mode
    name = Path(protocol_file).name
    if name.startswith("CASIA_CeFA@") or name.startswith("CASIA_SURF@"):
        return "repo"
    return "cefa"


def load_cefa_protocol(
    root_dir: str,
    protocol_file: Optional[Union[str, Sequence[str]]] = None,
    cefa_label_mode: str = "cefa",
    frames_per_video: int = 1,
) -> List[CeFASample]:
    """Load CASIA-SURF CeFA samples from protocol txt/csv or directory tree.

    Args:
        root_dir: Root directory containing CeFA images.
        protocol_file: Path (or comma-separated paths / sequence of paths) to protocol `.txt` or `.csv`.
            If None, scans subdirectories.
        cefa_label_mode:
            - "cefa": raw `1 = Real, 0 = Spoof` -> converted to `0 = Real, 1 = Spoof` (Challenge 4@N protocols).
            - "repo": raw `0 = Real, 1 = Spoof` -> kept as `0 = Real, 1 = Spoof` (Official CASIA_CeFA@p* protocols).
            - "auto": detects `CASIA_CeFA@` / `CASIA_SURF@` -> "repo", else "cefa".
        frames_per_video: Number of uniformly spaced IR frames to sample when a protocol entry
            points to a video directory (default: 1 = first frame).
    """
    if cefa_label_mode not in ("cefa", "repo", "auto"):
        raise ValueError(f"Unsupported cefa_label_mode: {cefa_label_mode!r}")

    root = Path(root_dir)
    samples: List[CeFASample] = []

    proto_files: List[str] = []
    if isinstance(protocol_file, str):
        proto_files = [p.strip() for p in protocol_file.split(",") if p.strip()]
    elif protocol_file is not None:
        proto_files = [str(p).strip() for p in protocol_file if str(p).strip()]

    existing_protos = [p for p in proto_files if os.path.isfile(p)]
    if proto_files and not existing_protos:
        raise FileNotFoundError(f"Protocol file(s) not found: {proto_files}")

    if existing_protos:
        dedupe = len(existing_protos) > 1
        seen_paths: set[str] = set()
        for pf in existing_protos:
            eff_mode = _resolve_protocol_label_mode(pf, cefa_label_mode)
            skipped_tokens: List[str] = []
            unlabeled_lines = 0
            pf_loaded = 0
            with open(pf, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.replace(",", " ").split()
                    if len(parts) < 2:
                        unlabeled_lines += 1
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
                        unlabeled_lines += 1
                        continue

                    if eff_mode == "cefa":
                        label = 0 if raw_label == 1 else 1
                    else:
                        label = 0 if raw_label == 0 else 1

                    ir_paths: List[Path] = []
                    for tok in reversed(path_tokens):
                        if "ir" in tok.lower():
                            ir_paths = _resolve_ir_paths(
                                _resolve_split_root(root, tok),
                                tok,
                                frames_per_video=frames_per_video,
                            )
                            if ir_paths:
                                break
                    if not ir_paths:
                        for tok in reversed(path_tokens):
                            ir_paths = _resolve_ir_paths(
                                _resolve_split_root(root, tok),
                                tok,
                                frames_per_video=frames_per_video,
                            )
                            if ir_paths:
                                break

                    if not ir_paths:
                        skipped_tokens.append("/".join(path_tokens))
                        continue

                    for ir_path in ir_paths:
                        ir_str = str(ir_path)
                        if dedupe and ir_str in seen_paths:
                            continue
                        if dedupe:
                            seen_paths.add(ir_str)
                        atk = infer_attack_type(ir_str, label, explicit_atk)
                        samples.append(CeFASample(ir_str, label, atk))
                        pf_loaded += 1

            if not pf_loaded and unlabeled_lines and not skipped_tokens:
                raise ValueError(
                    f"协议文件 {pf} 的 {unlabeled_lines} 行均不含标签列，"
                    "疑似提交模板（test_res/dev_res）；评测需要带标签的协议，"
                    "请使用带标签的 dev/train 协议"
                )

            if unlabeled_lines:
                warnings.warn(
                    f"协议文件 {pf} 有 {unlabeled_lines} 行不含标签列被跳过；"
                    "若为官方提交模板请改用带标签协议",
                    stacklevel=2,
                )

            if skipped_tokens:
                warnings.warn(
                    f"{len(skipped_tokens)}/{len(skipped_tokens) + pf_loaded} 条有标签"
                    f"协议样本未解析到 IR 文件被跳过，示例: {skipped_tokens[:3]}；"
                    "请检查数据根目录与 ir/ 目录完整性",
                    stacklevel=2,
                )
        return samples

    if _looks_like_cefa_layout(root):
        raise ValueError(
            "检测到 CeFA 目录布局（样本目录下含 profile/rgb/depth 模态），"
            "无协议扫描拿不到 live/spoof 标签，会把所有样本误标为 spoof；"
            "请显式传入 protocol_file"
        )

    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith(".") or p.suffix.lower() not in img_exts:
            continue
        rel = str(p.relative_to(root)).lower()
        rel_parts = [part for part in Path(rel).parts]
        if "ir" not in rel_parts and any(
            part in _NON_IR_MODALITIES for part in rel_parts
        ):
            continue
        if "ir" not in rel_parts and _IR_SUFFIX_RE.search(Path(rel).stem):
            continue
        tokens = set(re.split(r"[/\\_\-.]+", rel))
        is_real = bool(
            tokens & {"real", "live", "living", "bonafide", "bona_fide"}
        ) or ("bona_fide" in rel)
        label = 0 if is_real else 1
        atk = infer_attack_type(rel, label)
        samples.append(CeFASample(str(p), label, atk))
    return samples


def _extract_surf_attack_type(ir_path: Path, label: int) -> str:
    if label == 0:
        return "real"
    for part in reversed(ir_path.parts):
        if part.endswith(".rssdk"):
            return part[: -len(".rssdk")]
    return UNKNOWN_ATTACK


def load_casia_surf_protocol(
    surf_root: str,
    splits: Sequence[str] = ("train",),
    protocol_level: str = "video",
    frames_per_video: int = 1,
) -> List[CeFASample]:
    """Load CASIA-SURF single-modal IR samples from official protocol files.

    Official CASIA-SURF splits & attack coverage:
      - `train`: 04_en_b, 05_enm_s, 06_enm_b + real (recommended for cross-dataset model selection)
      - `dev` / `test`: 01_e_s, 02_e_b, 03_en_s + real (reserved for final held-out testing)
    """
    root = Path(surf_root)
    proto_dir = root / "protocol"
    if not proto_dir.is_dir():
        raise FileNotFoundError(
            f"未找到 CASIA-SURF 协议目录: {proto_dir}，请确认路径指向 CASIA_SURF 根目录"
        )

    samples: List[CeFASample] = []
    seen_paths: set[str] = set()

    for split in splits:
        proto_file = proto_dir / f"CASIA_SURF@p1_{protocol_level}_{split}.txt"
        if not proto_file.is_file():
            raise FileNotFoundError(f"CASIA-SURF 协议文件不存在: {proto_file}")

        skipped = 0
        loaded = 0
        with open(proto_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                rel_token, raw_lbl = parts[0], int(parts[1])
                # CASIA-SURF official convention: 0 = live (Real), 1 = fake (Spoof)
                label = 0 if raw_lbl == 0 else 1
                clean_rel = rel_token.replace("\\", "/").lstrip("/")
                if clean_rel.startswith("CASIA_SURF/"):
                    clean_rel = clean_rel[len("CASIA_SURF/") :]
                rewritten = [
                    "ir" if p.lower() == "color" else p for p in clean_rel.split("/")
                ]
                target = root.joinpath(*rewritten)
                ir_paths = _as_ir_samples(target, frames_per_video=frames_per_video)
                if not ir_paths:
                    skipped += 1
                    continue
                for ir_path in ir_paths:
                    ir_str = str(ir_path)
                    if ir_str in seen_paths:
                        continue
                    seen_paths.add(ir_str)
                    atk = _extract_surf_attack_type(ir_path, label)
                    samples.append(CeFASample(ir_str, label, atk))
                    loaded += 1

        if skipped:
            warnings.warn(
                f"CASIA-SURF {proto_file.name}: {skipped} 条样本未找到对应 IR 图像被跳过",
                stacklevel=2,
            )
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
        p_real_occlusion: float = 0.15,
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
        self.p_real_occlusion = p_real_occlusion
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

    def apply_sunglass_or_mask_occlusion(
        self, img: np.ndarray, py_rng: Any = random
    ) -> np.ndarray:
        """Apply synthetic sunglasses (dark band) or face mask (bright lower block).

        Shared by both bona fide and spoof samples during training so the model
        does not learn a spurious shortcut 'occlusion => spoof'.
        """
        h, w = img.shape[:2]
        out_img = img.copy()
        if py_rng.random() < 0.5:
            y1 = int(h * py_rng.uniform(0.24, 0.30))
            y2 = int(h * py_rng.uniform(0.42, 0.48))
            x1 = int(w * py_rng.uniform(0.12, 0.20))
            x2 = int(w * py_rng.uniform(0.80, 0.88))
            out_img[y1:y2, x1:x2] = py_rng.randint(10, 45)
        else:
            y1 = int(h * py_rng.uniform(0.54, 0.60))
            y2 = int(h * py_rng.uniform(0.88, 0.95))
            x1 = int(w * py_rng.uniform(0.14, 0.20))
            x2 = int(w * py_rng.uniform(0.80, 0.86))
            out_img[y1:y2, x1:x2] = py_rng.randint(150, 230)
        return out_img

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
            out_img = self.apply_sunglass_or_mask_occlusion(spoof_img, py_rng=py_rng)
            real_region = np.zeros((h, w), dtype=np.float32)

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
            if py_rng.random() < self.p_real_occlusion:
                img = self.apply_sunglass_or_mask_occlusion(img, py_rng=py_rng)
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
        """取受试者身份键。

        CeFA 目录形如 ``1_186_3_1_4``（种族_受试者_...），同一受试者的
        real/spoof 目录仅后三段不同，因此身份键取前两段；dev/test 的纯数字
        目录（如 ``003000``）保持原样。
        """
        parts = Path(ir_path).parts
        if len(parts) < 3:
            return ""
        folder = parts[-3]
        tokens = folder.split("_")
        if len(tokens) >= 2 and tokens[0].isdigit() and tokens[1].isdigit():
            return "_".join(tokens[:2])
        return folder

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
