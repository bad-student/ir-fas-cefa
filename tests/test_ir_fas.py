"""Comprehensive unit & integration tests for ir-fas-cefa."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ir_fas.config import IRFASConfig
from ir_fas.dataset import (
    ATTACK_CATEGORIES,
    CASIACeFAIRDataset,
    IRSpoofAugmentor,
    SyntheticIRCeFADataset,
    generate_ir_ft,
    load_cefa_protocol,
)
from ir_fas.losses import IRMultiTaskLoss
from ir_fas.metrics import compute_iso_metrics
from ir_fas.model import RepCDC2d, build_ir_minifas_cdc, summarize_edge_budget


class TestIRFASProject(unittest.TestCase):
    def test_config_roundtrip(self):
        cfg = IRFASConfig.from_json(
            str(PROJECT_ROOT / "configs" / "cefa_ir_default.json")
        )
        self.assertEqual(cfg.input_size, 128)
        self.assertEqual(cfg.mask_size, 16)
        self.assertEqual(cfg.conv6_kernel, (8, 8))

    def test_repcdc_reparameterization_equivalence(self):
        torch.manual_seed(0)
        for groups in (1, 16):
            layer = RepCDC2d(
                16, 16, kernel_size=3, stride=1, padding=1, groups=groups, theta=0.7
            )
            layer.eval()
            x = torch.randn(2, 16, 32, 32)
            with torch.no_grad():
                y_before = layer(x)
                layer.reparameterize()
                y_after = layer(x)
            self.assertTrue(layer.deployed)
            self.assertTrue(torch.allclose(y_before, y_after, atol=1e-5, rtol=1e-5))

    def test_model_shapes_deploy_equivalence_and_budget(self):
        model = build_ir_minifas_cdc(
            input_size=128, num_channels=1, include_aux_heads=True
        )
        x = torch.randn(3, 1, 128, 128)

        model.train()
        cls_logits, ft_pred, pix_logits = model(x)
        self.assertEqual(cls_logits.shape, (3, 2))
        self.assertEqual(ft_pred.shape, (3, 1, 16, 16))
        self.assertEqual(pix_logits.shape, (3, 1, 16, 16))

        model.eval()
        with torch.no_grad():
            eval_logits = model(x)
            deploy_model = model.get_deploy_model()
            deploy_logits = deploy_model(x)

        self.assertEqual(eval_logits.shape, (3, 2))
        self.assertIsNone(deploy_model.ft_generator)
        self.assertIsNone(deploy_model.pix_head)
        self.assertTrue(torch.allclose(eval_logits, deploy_logits, atol=1e-5, rtol=1e-5))

        train_budget = summarize_edge_budget(model, input_size=128)
        budget = summarize_edge_budget(deploy_model, input_size=128)
        self.assertEqual(train_budget["macs"], budget["macs"])
        self.assertLess(budget["params_M"], 1.8)
        self.assertLess(budget["macs_M"], 120.0)

        # Verify width_mult=0.25 (where cfg[48] == embedding_size) and non-128 input_size
        small_model = build_ir_minifas_cdc(
            input_size=112, num_channels=1, width_mult=0.25, include_aux_heads=False
        )
        small_model.eval()
        with torch.no_grad():
            small_out = small_model(torch.randn(2, 1, 112, 112))
        self.assertEqual(small_out.shape, (2, 2))

    def test_multitask_loss_backward(self):
        model = build_ir_minifas_cdc(
            input_size=128, num_channels=1, include_aux_heads=True
        )
        criterion = IRMultiTaskLoss()
        x = torch.randn(4, 1, 128, 128)
        ft_tgt = torch.rand(4, 1, 16, 16)
        pix_mask = torch.randint(0, 2, (4, 1, 16, 16)).float()
        labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)

        cls_logits, ft_pred, pix_logits = model(x)
        loss, stats = criterion(
            cls_logits, labels, ft_pred, ft_tgt, pix_logits, pix_mask
        )
        loss.backward()
        self.assertTrue(np.isfinite(stats["loss_total"]))

    def test_six_attack_synthesis_and_protocol_loader(self):
        aug = IRSpoofAugmentor(input_size=128, mask_size=16)
        real_img = np.full((128, 128), 160, dtype=np.uint8)
        spoof_img = np.full((128, 128), 90, dtype=np.uint8)

        occ_img = aug.apply_sunglass_or_mask_occlusion(spoof_img)
        self.assertEqual(occ_img.shape, (128, 128))
        self.assertFalse(np.array_equal(occ_img, spoof_img))

        glare_img = aug.apply_replay_screen_artifacts(spoof_img)
        self.assertEqual(glare_img.shape, (128, 128))

        curved_img = aug.apply_curved_paper_shading(spoof_img)
        self.assertEqual(curved_img.shape, (128, 128))

        ft = generate_ir_ft(glare_img, (16, 16))
        self.assertEqual(ft.shape, (16, 16))
        self.assertGreaterEqual(float(ft.min()), 0.0)
        self.assertLessEqual(float(ft.max()), 1.0)

        ds = SyntheticIRCeFADataset(num_samples=18, input_size=128, mask_size=16)
        ir_t, ft_t, pix_t, y_t, _ = ds[0]
        self.assertEqual(ir_t.shape, (1, 128, 128))
        self.assertEqual(ft_t.shape, (1, 16, 16))
        self.assertEqual(pix_t.shape, (1, 16, 16))
        self.assertIn(int(y_t.item()), (0, 1))
        self.assertEqual(set(ds.attack_types), set(ATTACK_CATEGORIES))

        # Verify deterministic stress evaluation produces identical samples across passes
        stress_ds = SyntheticIRCeFADataset(
            num_samples=18, input_size=128, mask_size=16, is_train=False, stress_eval=True
        )
        s1 = [stress_ds[i] for i in range(len(stress_ds))]
        s2 = [stress_ds[i] for i in range(len(stress_ds))]
        for a, b in zip(s1, s2):
            self.assertTrue(torch.equal(a[0], b[0]))
            self.assertEqual(a[4], b[4])

        # Test CeFA protocol label mapping (1=Real -> 0, 0=Spoof -> 1) and profile->ir fallback
        with tempfile.TemporaryDirectory() as tmp:
            import cv2

            ir_dir = Path(tmp) / "001" / "ir"
            ir_dir.mkdir(parents=True)
            profile_dir = Path(tmp) / "001" / "profile"
            profile_dir.mkdir(parents=True)
            cv2.imwrite(str(ir_dir / "real.png"), real_img)
            cv2.imwrite(str(profile_dir / "real.png"), np.zeros_like(real_img))
            # profile 存在但无 IR 对应文件：必须跳过，禁止静默回退到可见光图
            cv2.imwrite(str(profile_dir / "rgb_only.png"), np.zeros_like(real_img))
            cv2.imwrite(str(ir_dir / "replay.png"), spoof_img)
            cv2.imwrite(str(ir_dir / "sample.png"), spoof_img)
            proto = Path(tmp) / "proto.txt"
            proto.write_text(
                "001/profile/real.png 1\n"
                "001/ir/replay.png 0\n"
                "001/ir/sample.png 0\n"
                "001/profile/rgb_only.png 1\n",
                encoding="utf-8",
            )
            samples = load_cefa_protocol(tmp, str(proto), cefa_label_mode="cefa")
            self.assertEqual(len(samples), 3)
            self.assertTrue(Path(samples[0].ir_path).as_posix().endswith("/001/ir/real.png"))
            self.assertFalse(any("rgb_only" in s.ir_path for s in samples))
            self.assertEqual(samples[0].label, 0)
            self.assertEqual(samples[0].attack_type, "real")
            self.assertEqual(samples[1].label, 1)
            self.assertEqual(samples[1].attack_type, "replay_screen")
            self.assertEqual(samples[2].attack_type, "unknown")

    def test_iso_metrics_computation(self):
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        real_scores = np.array([0.95, 0.90, 0.85, 0.40, 0.60, 0.20, 0.10, 0.05])
        attacks = [
            "real",
            "real",
            "real",
            "real",
            "cutout_mask",
            "replay_screen",
            "print_flat",
            "mask_3d",
        ]
        m = compute_iso_metrics(y_true, real_scores, threshold=0.5, attack_types=attacks)
        self.assertAlmostEqual(m["bpcer"], 0.25, places=6)
        self.assertAlmostEqual(m["apcer_overall"], 0.25, places=6)
        self.assertAlmostEqual(m["apcer_max"], 1.0, places=6)
        self.assertAlmostEqual(m["acer"], 0.625, places=6)
        self.assertEqual(m["per_attack_apcer"]["cutout_mask"], 1.0)
        self.assertEqual(m["per_attack_apcer"]["mask_3d"], 0.0)

    def test_redirect_to_ir_covers_all_non_ir_modalities(self):
        from ir_fas.dataset import _NON_IR_MODALITIES, _redirect_to_ir

        # 目录式 token：路径段改写
        self.assertEqual(_redirect_to_ir("001/profile/0001.jpg"), "001/ir/0001.jpg")
        # 文件名后缀改写：集合内每个模态都应命中（单一事实来源回归保障）
        for m in _NON_IR_MODALITIES:
            self.assertEqual(
                _redirect_to_ir(f"001/photo_{m}.jpg"), "001/photo_ir.jpg"
            )
        self.assertIsNone(_redirect_to_ir("001/ir/0001.jpg"))
        self.assertIsNone(_redirect_to_ir("001/0001.jpg"))

    def test_protocol_loader_warns_on_missing_ir(self):
        import cv2
        import warnings as warnings_mod

        with tempfile.TemporaryDirectory() as tmp:
            ir_dir = Path(tmp) / "001" / "ir"
            ir_dir.mkdir(parents=True)
            cv2.imwrite(str(ir_dir / "ok.png"), np.zeros((8, 8), dtype=np.uint8))
            proto = Path(tmp) / "proto.txt"
            proto.write_text(
                "001/ir/ok.png 1\n001/profile/missing.png 0\n", encoding="utf-8"
            )
            with warnings_mod.catch_warnings(record=True) as caught:
                warnings_mod.simplefilter("always")
                samples = load_cefa_protocol(tmp, str(proto), cefa_label_mode="cefa")
            self.assertEqual(len(samples), 1)
            self.assertEqual(len(caught), 1)
            self.assertIn("未解析到 IR", str(caught[0].message))
            self.assertIn("001/profile/missing.png", str(caught[0].message))

    def test_split_root_autodetect(self):
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            train_ir = Path(tmp) / "phase1" / "train" / "001" / "ir"
            train_ir.mkdir(parents=True)
            (Path(tmp) / "phase1" / "train" / "001" / "profile").mkdir()
            cv2.imwrite(str(train_ir / "0001.png"), np.zeros((8, 8), dtype=np.uint8))
            test_ir = Path(tmp) / "phase2" / "test" / "001" / "ir"
            test_ir.mkdir(parents=True)
            cv2.imwrite(str(test_ir / "0001.png"), np.zeros((8, 8), dtype=np.uint8))
            proto = Path(tmp) / "proto.txt"
            proto.write_text(
                "train/001/profile/0001.png 1\ntest/001 1\n", encoding="utf-8"
            )
            # 传数据集总目录，按 token 前缀自动定位 phase1/phase2
            samples = load_cefa_protocol(tmp, str(proto), cefa_label_mode="cefa")
            self.assertEqual(len(samples), 2)
            self.assertIn("/phase1/train/001/ir/", Path(samples[0].ir_path).as_posix())
            self.assertIn("/phase2/test/001/ir/", Path(samples[1].ir_path).as_posix())

    def test_unlabeled_protocol_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            proto = Path(tmp) / "proto.txt"
            proto.write_text("test/000001\ntest/000002\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_cefa_protocol(tmp, str(proto))
            self.assertIn("不含标签列", str(ctx.exception))

    def test_subject_key_groups_cefa_identity(self):
        self.assertEqual(
            CASIACeFAIRDataset._subject_key("/x/train/1_186_3_1_4/ir/0001.jpg"),
            "1_186",
        )
        self.assertEqual(
            CASIACeFAIRDataset._subject_key("/x/train/1_186_1_1_1/ir/0001.jpg"),
            "1_186",
        )
        self.assertEqual(
            CASIACeFAIRDataset._subject_key("/x/dev/003000/ir/0001.jpg"), "003000"
        )

    def test_cefa_folder_attack_mapping(self):
        from ir_fas.dataset import UNKNOWN_ATTACK, infer_attack_type

        self.assertEqual(
            infer_attack_type("/x/train/1_000_3_1_4/ir/0001.jpg", 1),
            "replay_screen",
        )
        self.assertEqual(
            infer_attack_type("/x/train/1_000_1_1_1/ir/0001.jpg", 0), "real"
        )
        # dev/test 纯数字目录不编码攻击类型，保持 unknown
        self.assertEqual(
            infer_attack_type("/x/test/000001/ir/0001.jpg", 1), UNKNOWN_ATTACK
        )
        # 未命中的 5 段数字目录不终止扫描，继续向叶方向找真正的 CeFA 目录
        self.assertEqual(
            infer_attack_type("/x/2024_01_15_10_30/train/1_000_3_1_4/ir/0001.jpg", 1),
            "replay_screen",
        )
        self.assertEqual(
            infer_attack_type("/x/2024_01_15_10_30/train/1_000_1_1_1/ir/0001.jpg", 1),
            UNKNOWN_ATTACK,
        )

    def test_mixed_protocol_warns_on_unlabeled_lines(self):
        import warnings as warnings_mod

        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            ir_dir = Path(tmp) / "001" / "ir"
            ir_dir.mkdir(parents=True)
            cv2.imwrite(str(ir_dir / "ok.png"), np.zeros((8, 8), dtype=np.uint8))
            proto = Path(tmp) / "proto.txt"
            proto.write_text(
                "001/ir/ok.png 1\n001/ir/ok.png 0\nno_label_line_1\nno_label_line_2\n",
                encoding="utf-8",
            )
            with warnings_mod.catch_warnings(record=True) as caught:
                warnings_mod.simplefilter("always")
                samples = load_cefa_protocol(tmp, str(proto), cefa_label_mode="cefa")
            # 带标签行正确加载，无标签行跳过且发出警告
            self.assertEqual(len(samples), 2)
            unlabeled = [
                w for w in caught if "不含标签列" in str(w.message)
            ]
            self.assertEqual(len(unlabeled), 1)
            self.assertIn("2 行", str(unlabeled[0].message))

    def test_directory_scan_rejects_cefa_layout(self):
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "001" / "profile").mkdir(parents=True)
            ir_dir = Path(tmp) / "001" / "ir"
            ir_dir.mkdir()
            cv2.imwrite(str(ir_dir / "0001.png"), np.zeros((8, 8), dtype=np.uint8))
            with self.assertRaises(ValueError) as ctx:
                load_cefa_protocol(tmp)
            self.assertIn("protocol_file", str(ctx.exception))

    def test_is_ir_modality_path(self):
        from ir_fas.dataset import is_ir_modality_path

        self.assertTrue(is_ir_modality_path("/x/train/001/ir/0001.jpg"))
        self.assertFalse(is_ir_modality_path("/x/train/001/profile/0001.jpg"))
        self.assertFalse(is_ir_modality_path("/x/train/001/depth/0001.jpg"))
        self.assertFalse(is_ir_modality_path("/x/train/001/photo_profile.jpg"))
        self.assertTrue(is_ir_modality_path("/x/calib/0001.jpg"))
        # 祖先目录名恰为 ir 时，内层 profile/depth 仍应被判为非 IR
        self.assertFalse(is_ir_modality_path("/data/ir/CeFA/001/profile/0001.jpg"))
        self.assertFalse(is_ir_modality_path("/data/ir/CeFA/001/depth/0001.jpg"))
        self.assertFalse(is_ir_modality_path("/x/train/001/ir/face_rgb.jpg"))
        self.assertTrue(is_ir_modality_path("/data/profile_backup/001/ir/0001.jpg"))

    def test_first_image_skips_hidden_appledouble_files(self):
        import cv2

        from ir_fas.dataset import _first_image_in_dir

        with tempfile.TemporaryDirectory() as tmp:
            ir_dir = Path(tmp) / "ir"
            ir_dir.mkdir()
            (ir_dir / "._0001.jpg").write_bytes(b"appledouble")
            cv2.imwrite(str(ir_dir / "0001.jpg"), np.zeros((8, 8), dtype=np.uint8))
            picked = _first_image_in_dir(ir_dir)
            self.assertIsNotNone(picked)
            self.assertEqual(picked.name, "0001.jpg")

    def test_missing_ir_with_unlabeled_line_does_not_misdiagnose_template(self):
        import warnings as warnings_mod

        with tempfile.TemporaryDirectory() as tmp:
            proto = Path(tmp) / "proto.txt"
            proto.write_text(
                "001/profile/missing.png 1\nbad_unlabeled_line\n", encoding="utf-8"
            )
            with warnings_mod.catch_warnings(record=True) as caught:
                warnings_mod.simplefilter("always")
                samples = load_cefa_protocol(tmp, str(proto), cefa_label_mode="cefa")
            self.assertEqual(samples, [])
            msgs = [str(w.message) for w in caught]
            self.assertTrue(any("未解析到 IR" in m for m in msgs))
            self.assertTrue(any("不含标签列" in m for m in msgs))

    def test_attack_type_matches_ancestor_dirs_but_not_temp_prefix(self):
        from ir_fas.dataset import UNKNOWN_ATTACK, infer_attack_type

        # 关键词位于祖先目录（自定义布局）应被识别
        self.assertEqual(
            infer_attack_type("/data/print_flat/002/ir/x.png", 1), "print_flat"
        )
        # 绝对路径前缀中的无关词（/var/folders 的 "fold"）不应造成误判
        self.assertEqual(
            infer_attack_type(
                "/var/folders/xy/abc/T/tmpq1w2e3/001/ir/sample.png", 1
            ),
            UNKNOWN_ATTACK,
        )

    def test_resolve_threshold_priority(self):
        from evaluate import _resolve_threshold

        self.assertAlmostEqual(_resolve_threshold(0.3, [None]), 0.3)
        self.assertAlmostEqual(
            _resolve_threshold(None, [None], ckpt_threshold=0.42), 0.42
        )

    def test_inference_import_keeps_torch_out(self):
        import subprocess

        code = (
            "import sys; sys.path.insert(0, r'%s'); "
            "import ir_fas.inference; "
            "print('torch' in sys.modules)"
        ) % str(PROJECT_ROOT / "src")
        out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
        self.assertEqual(out, "False")

    def test_data_augmentation_seed_is_reproducible_within_epoch(self):
        ds = SyntheticIRCeFADataset(num_samples=9, input_size=128, mask_size=16)
        ds.set_epoch(3)
        first = [ds[i] for i in range(len(ds))]
        second = [ds[i] for i in range(len(ds))]
        for a, b in zip(first, second):
            self.assertTrue(torch.equal(a[0], b[0]))

    def test_onnx_export_quantization_and_inference(self):
        import warnings
        from export_onnx_int8 import (
            export_deploy_onnx,
            load_trained_model,
            quantize_onnx_int8,
            verify_reparameterization_equivalence,
        )
        from ir_fas.inference import IRLivenessONNXPredictor

        train_model = build_ir_minifas_cdc(
            input_size=128, num_channels=1, include_aux_heads=True
        )
        deploy_model = train_model.get_deploy_model()
        diff = verify_reparameterization_equivalence(train_model, deploy_model, 128)
        self.assertLess(diff, 1e-4)

        with tempfile.TemporaryDirectory() as tmp:
            import cv2

            # Verify checkpoint roundtrip preserves se_module.* weights and handles DDP module. prefix
            ckpt_path = os.path.join(tmp, "ckpt.pth")
            ddp_state = {f"module.{k}": v for k, v in train_model.state_dict().items()}
            torch.save(
                {
                    "model_state_dict": ddp_state,
                    "config": {"input_size": 128, "decision_threshold": 0.42},
                },
                ckpt_path,
            )
            loaded_model, loaded_size, loaded_cfg = load_trained_model(ckpt_path)
            self.assertEqual(loaded_size, 128)
            self.assertAlmostEqual(float(loaded_cfg["decision_threshold"]), 0.42)
            probe = torch.randn(2, 1, 128, 128)
            train_model.eval()
            with torch.no_grad():
                self.assertTrue(
                    torch.allclose(train_model(probe), loaded_model(probe), atol=1e-6)
                )

            fp32_path = os.path.join(tmp, "ir_fp32.onnx")
            int8_dyn_path = os.path.join(tmp, "ir_int8_dyn.onnx")
            int8_stat_path = os.path.join(tmp, "ir_int8_stat.onnx")

            calib_dir = os.path.join(tmp, "calib")
            os.makedirs(calib_dir, exist_ok=True)
            for i in range(3):
                cv2.imwrite(
                    os.path.join(calib_dir, f"calib_{i}.png"),
                    np.random.randint(0, 255, (160, 160), dtype=np.uint8),
                )

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", torch.jit.TracerWarning)
                export_deploy_onnx(
                    deploy_model, fp32_path, input_size=128, decision_threshold=0.42
                )
                tracer_warns = [
                    w for w in caught if issubclass(w.category, torch.jit.TracerWarning)
                ]
                self.assertEqual(len(tracer_warns), 0)

            quantize_onnx_int8(
                fp32_path,
                int8_dyn_path,
                input_size=128,
                quant_mode="dynamic",
                decision_threshold=0.42,
            )
            with self.assertRaises(ValueError):
                quantize_onnx_int8(
                    fp32_path,
                    os.path.join(tmp, "ir_int8_nocalib.onnx"),
                    input_size=128,
                    quant_mode="static",
                )
            quantize_onnx_int8(
                fp32_path,
                int8_stat_path,
                input_size=128,
                quant_mode="static",
                calib_dir=calib_dir,
                decision_threshold=0.42,
            )

            self.assertTrue(os.path.isfile(fp32_path))
            self.assertTrue(os.path.isfile(int8_dyn_path))
            self.assertTrue(os.path.isfile(int8_stat_path))

            predictor = IRLivenessONNXPredictor(
                int8_stat_path, input_size=128, use_clahe=True
            )
            self.assertAlmostEqual(predictor.threshold, 0.42, places=4)
            dummy_ir = np.random.randint(0, 255, (160, 160), dtype=np.uint8)
            res = predictor.predict(dummy_ir)
            self.assertIn(res["status"], ("real", "spoof"))
            self.assertAlmostEqual(
                res["real_prob"] + res["spoof_prob"], 1.0, places=4
            )

            dummy_u16 = np.random.randint(0, 65535, (160, 160), dtype=np.uint16)
            dummy_bgr = np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8)
            batch_res = predictor.predict_batch([dummy_u16, dummy_bgr])
            self.assertEqual(len(batch_res), 2)

            img_path = os.path.join(tmp, "sample.png")
            cv2.imwrite(img_path, dummy_ir)
            file_res = predictor.predict_file(img_path)
            self.assertIn(file_res["status"], ("real", "spoof"))

    def test_apcer_at_fixed_bpcer(self):
        from ir_fas.metrics import compute_apcer_at_bpcers

        # 20 real scores: 0.05, 0.10, ..., 1.00; 4 spoof scores
        y_true = np.array([0] * 20 + [1] * 4)
        real_scores = np.concatenate(
            [np.linspace(0.05, 1.0, 20), np.array([0.80, 0.20, 0.08, 0.01])]
        )
        attacks = ["real"] * 20 + ["04_en_b", "04_en_b", "05_enm_s", "06_enm_b"]
        res = compute_apcer_at_bpcers(
            y_true, real_scores, target_bpcers=(0.05, 0.10), attack_types=attacks
        )
        # At BPCER=0.05 (k=1): threshold = 0.10 -> real[0]=0.05 rejected (1/20=0.05)
        # Spoof >= 0.10: 0.80, 0.20 -> 2/4 = 0.50 overall; 04_en_b=1.0
        bp5 = res["bpcer=0.05"]
        self.assertLessEqual(bp5["actual_bpcer"], 0.05 + 1e-9)
        self.assertAlmostEqual(bp5["threshold"], 0.10, places=6)
        self.assertAlmostEqual(bp5["apcer_overall"], 0.50, places=6)
        self.assertAlmostEqual(bp5["apcer_max"], 1.0, places=6)

        m = compute_iso_metrics(y_true, real_scores, threshold=0.5, attack_types=attacks)
        self.assertIn("apcer_at_bpcer", m)
        self.assertIn("bpcer=0.05", m["apcer_at_bpcer"])

    def test_multiframe_cefa_and_surf_loaders(self):
        import cv2

        from ir_fas.dataset import load_casia_surf_protocol

        with tempfile.TemporaryDirectory() as tmp:
            cefa_root = Path(tmp) / "CASIA_CeFA"
            for folder, n_frames in [
                ("Ethnicity/AF/AF-001/1_001_1_1_1/ir", 10),
                ("Ethnicity/AF/AF-001/1_001_1_1_2/ir", 10),
                ("Ethnicity/AF/AF-001/1_001_1_1_3/ir", 10),
                ("Mask/3D-Mask/002/1_002_1_1_2_1_3/ir", 4),
            ]:
                d = cefa_root / folder
                d.mkdir(parents=True)
                for i in range(n_frames):
                    cv2.imwrite(str(d / f"{i+1:04d}.jpg"), np.zeros((8, 8), dtype=np.uint8))

            proto = cefa_root / "protocol" / "CASIA_CeFA@p4.1_video_dev.txt"
            proto.parent.mkdir(parents=True)
            proto.write_text(
                "CASIA_CeFA/Ethnicity/AF/AF-001/1_001_1_1_1/color 0\n"
                "CASIA_CeFA/Ethnicity/AF/AF-001/1_001_1_1_2/color 1\n"
                "CASIA_CeFA/Ethnicity/AF/AF-001/1_001_1_1_3/color 1\n"
                "CASIA_CeFA/Mask/3D-Mask/002/1_002_1_1_2_1_3/color 1\n",
                encoding="utf-8",
            )
            samples = load_cefa_protocol(
                str(cefa_root), str(proto), cefa_label_mode="auto", frames_per_video=5
            )
            # 5 + 5 + 5 + 4 = 19 frames
            self.assertEqual(len(samples), 19)
            self.assertEqual(sum(s.label == 0 for s in samples), 5)
            self.assertEqual(sum(s.label == 1 for s in samples), 14)
            atks = {s.attack_type for s in samples}
            self.assertEqual(atks, {"real", "print_curved", "print_flat", "mask_3d"})

            # Test CASIA-SURF protocol loader
            surf_root = Path(tmp) / "CASIA_SURF"
            for folder in [
                "Data/Training/real_part/S1/real.rssdk/ir",
                "Data/Training/fake_part/S1/04_en_b.rssdk/ir",
            ]:
                d = surf_root / folder
                d.mkdir(parents=True)
                for i in range(6):
                    cv2.imwrite(str(d / f"{i+1:04d}.jpg"), np.zeros((8, 8), dtype=np.uint8))
            surf_proto = surf_root / "protocol" / "CASIA_SURF@p1_video_train.txt"
            surf_proto.parent.mkdir(parents=True)
            surf_proto.write_text(
                "CASIA_SURF/Data/Training/real_part/S1/real.rssdk/color 0\n"
                "CASIA_SURF/Data/Training/fake_part/S1/04_en_b.rssdk/color 1\n",
                encoding="utf-8",
            )
            surf_samples = load_casia_surf_protocol(
                str(surf_root), splits=("train",), protocol_level="video", frames_per_video=3
            )
            self.assertEqual(len(surf_samples), 6)
            self.assertEqual(sum(s.label == 0 for s in surf_samples), 3)
            self.assertEqual({s.attack_type for s in surf_samples}, {"real", "04_en_b"})

    def test_selection_score_prefers_cross_domain_metrics(self):
        from train_cloud import compute_selection_score

        val_m = {
            "roc_auc": 1.0,
            "apcer_at_bpcer": {"bpcer=0.05": {"apcer_overall": 0.0}},
        }
        cross_m = {
            "roc_auc": 0.80,
            "apcer_at_bpcer": {"bpcer=0.05": {"apcer_overall": 0.40}},
        }
        score, _ = compute_selection_score(val_m, cross_m, "cross_composite")
        self.assertAlmostEqual(score, 0.5 * 0.80 + 0.5 * 0.60, places=6)
        score_auc, _ = compute_selection_score(val_m, cross_m, "cross_auc")
        self.assertAlmostEqual(score_auc, 0.80, places=6)

    def test_focal_and_label_smoothing_mutually_exclusive(self):
        from ir_fas.losses import FocalCrossEntropyLoss

        with self.assertRaises(ValueError):
            FocalCrossEntropyLoss(gamma=1.5, label_smoothing=0.05)

        # Standard CE + label smoothing (new default)
        loss_ce_ls = FocalCrossEntropyLoss(gamma=0.0, label_smoothing=0.05)
        logits = torch.randn(4, 2)
        labels = torch.tensor([0, 1, 0, 1])
        self.assertTrue(torch.isfinite(loss_ce_ls(logits, labels)))

        # Pure focal without label smoothing
        loss_focal = FocalCrossEntropyLoss(gamma=1.5, label_smoothing=0.0)
        self.assertTrue(torch.isfinite(loss_focal(logits, labels)))

    def test_real_samples_receive_occlusion_without_flipping_label(self):
        aug = IRSpoofAugmentor(
            input_size=128, mask_size=16, p_occlusion=1.0, p_ir_illum=0.0
        )
        real_img = np.full((128, 128), 120, dtype=np.uint8)
        out_img, pix_mask, label, atk = aug(
            real_img, label=0, attack_type="real", is_train=True, seed=123
        )
        self.assertEqual(label, 0)
        self.assertEqual(atk, "real")
        self.assertTrue(np.allclose(pix_mask, 1.0))
        # Occlusion must modify image pixels
        self.assertFalse(np.array_equal(out_img, real_img))

    def test_temperature_scaling_and_deploy_folding(self):
        from ir_fas.metrics import fit_temperature_scaling

        # Overconfident logits with some mistakes should yield T > 1 and lower NLL
        rng = np.random.RandomState(0)
        y = np.array([0] * 50 + [1] * 50)
        logits = np.zeros((100, 2), dtype=np.float64)
        logits[:50, 0] = 12.0
        logits[50:, 1] = 12.0
        # Inject 10% errors so T=1 is severely overconfident
        logits[:5] = np.array([0.0, 12.0])
        logits[50:55] = np.array([12.0, 0.0])
        logits += rng.normal(0.0, 0.5, size=logits.shape)

        cal = fit_temperature_scaling(logits, y)
        self.assertGreater(cal["temperature"], 1.5)
        self.assertLess(cal["nll_after"], cal["nll_before"])

        # Verify algebraic folding of temperature into deploy_model.logits.weight
        model = build_ir_minifas_cdc(input_size=128, include_aux_heads=True)
        model.eval()
        T = float(cal["temperature"])
        deploy_model = model.get_deploy_model(temperature=T)
        x = torch.randn(3, 1, 128, 128)
        with torch.no_grad():
            y_train_scaled = model(x) / T
            y_deploy = deploy_model(x)
        self.assertTrue(torch.allclose(y_train_scaled, y_deploy, atol=1e-5, rtol=1e-5))

    def test_pixbis_deploy_fusion_and_onnx_export(self):
        from export_onnx_int8 import (
            export_deploy_onnx,
            quantize_onnx_int8,
            verify_reparameterization_equivalence,
        )
        from ir_fas.inference import IRLivenessONNXPredictor

        model = build_ir_minifas_cdc(
            input_size=128, include_aux_heads=True, pix_fusion_alpha=0.5
        )
        model.eval()

        # Deploy with alpha=0.5 & T=2.5 must keep pix_head, prune ft_generator, and match eval/T
        deploy_fused = model.get_deploy_model(temperature=2.5, pix_fusion_alpha=0.5)
        self.assertIsNone(deploy_fused.ft_generator)
        self.assertIsNotNone(deploy_fused.pix_head)
        diff = verify_reparameterization_equivalence(
            model, deploy_fused, 128, temperature=2.5, pix_fusion_alpha=0.5
        )
        self.assertLess(diff, 1e-4)

        # Verify parameter overhead is tiny (< 10k params over base)
        base_deploy = model.get_deploy_model(pix_fusion_alpha=0.0)
        self.assertIsNone(base_deploy.pix_head)
        base_budget = summarize_edge_budget(base_deploy, input_size=128)
        fused_budget = summarize_edge_budget(deploy_fused, input_size=128)
        self.assertLess(fused_budget["params"] - base_budget["params"], 10000)

        # Verify ONNX export + dynamic INT8 + inference works seamlessly with unchanged API
        with tempfile.TemporaryDirectory() as tmp:
            fp32_path = os.path.join(tmp, "fused_fp32.onnx")
            int8_path = os.path.join(tmp, "fused_int8.onnx")
            export_deploy_onnx(
                deploy_fused,
                fp32_path,
                input_size=128,
                decision_threshold=0.47,
                temperature=2.5,
                pix_fusion_alpha=0.5,
            )
            quantize_onnx_int8(
                fp32_path,
                int8_path,
                input_size=128,
                quant_mode="dynamic",
                decision_threshold=0.47,
                temperature=2.5,
                pix_fusion_alpha=0.5,
            )
            predictor = IRLivenessONNXPredictor(int8_path, input_size=128)
            self.assertAlmostEqual(predictor.threshold, 0.47, places=4)
            res = predictor.predict(np.random.randint(0, 255, (160, 160), dtype=np.uint8))
            self.assertIn(res["status"], ("real", "spoof"))

    def test_disable_ft_head_and_skip_fft_computation(self):
        model = build_ir_minifas_cdc(
            input_size=128, include_aux_heads=True, include_ft_head=False
        )
        self.assertIsNone(model.ft_generator)
        self.assertIsNotNone(model.pix_head)
        model.train()
        x = torch.randn(4, 1, 128, 128)
        cls_logits, ft_pred, pix_logits = model(x, return_aux=True)
        self.assertEqual(cls_logits.shape, (4, 2))
        self.assertIsNone(ft_pred)
        self.assertEqual(pix_logits.shape, (4, 1, 16, 16))

        criterion = IRMultiTaskLoss(lambda_ft=0.0)
        labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)
        pix_mask = torch.randint(0, 2, (4, 1, 16, 16)).float()
        loss, stats = criterion(
            cls_logits=cls_logits,
            labels=labels,
            ft_pred=ft_pred,
            ft_target=None,
            pix_logits=pix_logits,
            pix_mask=pix_mask,
        )
        loss.backward()
        self.assertEqual(stats["loss_ft"], 0.0)
        self.assertTrue(np.isfinite(stats["loss_total"]))

    def test_attack_balanced_sampler_and_disable_all_aux_heads(self):
        from ir_fas.dataset import CeFASample
        from train_cloud import build_attack_balanced_sampler

        # Construct imbalanced multi-domain samples: 100 CeFA real, 10 SURF real,
        # 100 print, 50 screen, 50 mask_3d, 10 surf 04_en_b, 10 surf 05_enm_s
        samples = (
            [CeFASample("CASIA_CeFA/r.jpg", 0, "real")] * 100
            + [CeFASample("CASIA_SURF/r.jpg", 0, "real")] * 10
            + [CeFASample("CASIA_CeFA/p.jpg", 1, "print_curved")] * 100
            + [CeFASample("CASIA_CeFA/s.jpg", 1, "replay_screen")] * 50
            + [CeFASample("CASIA_CeFA/m.jpg", 1, "mask_3d")] * 50
            + [CeFASample("CASIA_SURF/a.jpg", 1, "04_en_b")] * 10
            + [CeFASample("CASIA_SURF/b.jpg", 1, "05_enm_s")] * 10
        )
        sampler = build_attack_balanced_sampler(samples)
        w = np.asarray(sampler.weights, dtype=np.float64)
        # CeFA real mass == SURF real mass == 0.25
        self.assertAlmostEqual(float(w[:100].sum()), 0.25, places=6)
        self.assertAlmostEqual(float(w[100:110].sum()), 0.25, places=6)
        # 4 spoof families each get 0.125 mass
        self.assertAlmostEqual(float(w[110:210].sum()), 0.125, places=6)
        self.assertAlmostEqual(float(w[210:260].sum()), 0.125, places=6)
        self.assertAlmostEqual(float(w[260:310].sum()), 0.125, places=6)
        self.assertAlmostEqual(float(w[310:330].sum()), 0.125, places=6)

        # Model with both FT and PixBiS disabled should still return (logits, None, None) when return_aux=True
        model = build_ir_minifas_cdc(
            input_size=128,
            include_aux_heads=False,
            include_ft_head=False,
            include_pix_head=False,
        )
        model.train()
        logits, ft_pred, pix_logits = model(torch.randn(2, 1, 128, 128), return_aux=True)
        self.assertEqual(logits.shape, (2, 2))
        self.assertIsNone(ft_pred)
        self.assertIsNone(pix_logits)

    def test_stage_b_ir_fas_v2_no_prelu_export_and_static_int8(self):
        import cv2
        from export_onnx_int8 import (
            export_deploy_onnx,
            load_trained_model,
            quantize_onnx_int8,
            verify_reparameterization_equivalence,
        )
        from ir_fas.inference import IRLivenessONNXPredictor
        from ir_fas.model import build_ir_fas_model

        model = build_ir_fas_model(
            arch="ir_fas_v2",
            input_size=128,
            embedding_size=256,
            dropout_prob=0.25,
            cdc_theta=0.0,
            include_aux_heads=True,
            include_ft_head=False,
            include_pix_head=True,
        )
        # Zero PReLU anywhere in Stage-B backbone
        prelus = [
            name for name, mod in model.named_modules() if isinstance(mod, torch.nn.PReLU)
        ]
        self.assertEqual(prelus, [])

        model.train()
        x = torch.randn(4, 1, 128, 128)
        cls_logits, ft_pred, pix_logits = model(x, return_aux=True)
        self.assertEqual(cls_logits.shape, (4, 2))
        self.assertIsNone(ft_pred)
        self.assertEqual(pix_logits.shape, (4, 1, 16, 16))

        deploy = model.get_deploy_model(temperature=1.8, pix_fusion_alpha=0.0)
        self.assertIsNone(deploy.pix_head)
        diff = verify_reparameterization_equivalence(
            model, deploy, input_size=128, temperature=1.8, pix_fusion_alpha=0.0
        )
        self.assertLess(diff, 1e-4)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = os.path.join(tmp, "v2.pth")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "arch": "ir_fas_v2",
                        "input_size": 128,
                        "embedding_size": 256,
                        "cdc_theta": 0.0,
                        "temperature": 1.8,
                        "decision_threshold": 0.62,
                    },
                },
                ckpt_path,
            )
            loaded, loaded_sz, cfg = load_trained_model(ckpt_path)
            self.assertEqual(loaded_sz, 128)
            self.assertEqual(cfg["arch"], "ir_fas_v2")

            calib_dir = os.path.join(tmp, "calib")
            os.makedirs(calib_dir, exist_ok=True)
            for i in range(6):
                img = np.random.randint(10, 240, (128, 128), dtype=np.uint8)
                cv2.imwrite(os.path.join(calib_dir, f"ir_{i}.png"), img)

            fp32_path = os.path.join(tmp, "v2_fp32.onnx")
            int8_path = os.path.join(tmp, "v2_int8.onnx")
            export_deploy_onnx(
                loaded.get_deploy_model(temperature=1.8),
                fp32_path,
                input_size=128,
                decision_threshold=0.62,
                temperature=1.8,
            )
            quantize_onnx_int8(
                fp32_path,
                int8_path,
                input_size=128,
                quant_mode="static",
                calib_dir=calib_dir,
                calib_samples=6,
                calib_method="percentile",
                decision_threshold=0.62,
                temperature=1.8,
            )
            pred = IRLivenessONNXPredictor(int8_path, input_size=128)
            self.assertAlmostEqual(pred.threshold, 0.62, places=4)
            out = pred.predict(np.random.randint(0, 255, (128, 128), dtype=np.uint8))
            self.assertIn(out["status"], ("real", "spoof"))

    def test_geometric_aug_and_real_domain_balanced_sampler(self):
        from ir_fas.dataset import CeFASample, IRSpoofAugmentor
        from train_cloud import build_real_domain_balanced_sampler

        aug = IRSpoofAugmentor(input_size=128, p_geom_aug=1.0, p_ir_illum=0.0, p_occlusion=0.0)
        img = np.full((128, 128), 120, dtype=np.uint8)
        out1, _, _, _ = aug(img, label=0, attack_type="real", is_train=True, seed=123)
        out2, _, _, _ = aug(img, label=0, attack_type="real", is_train=True, seed=123)
        self.assertEqual(out1.shape, (128, 128))
        self.assertEqual(out1.dtype, np.uint8)
        np.testing.assert_array_equal(out1, out2)

        samples = (
            [CeFASample("CASIA_CeFA/r.jpg", 0, "real")] * 100
            + [CeFASample("CASIA_SURF/r.jpg", 0, "real")] * 10
            + [CeFASample("CASIA_CeFA/p.jpg", 1, "print_curved")] * 80
            + [CeFASample("CASIA_SURF/a.jpg", 1, "04_en_b")] * 20
        )
        sampler = build_real_domain_balanced_sampler(samples)
        w = np.asarray(sampler.weights, dtype=np.float64)
        self.assertAlmostEqual(float(w[:100].sum()), 0.25, places=6)
        self.assertAlmostEqual(float(w[100:110].sum()), 0.25, places=6)
        # Spoof keeps natural 80:20 ratio inside the 0.50 spoof mass
        self.assertAlmostEqual(float(w[110:190].sum()), 0.40, places=6)
        self.assertAlmostEqual(float(w[190:210].sum()), 0.10, places=6)


if __name__ == "__main__":
    unittest.main()
