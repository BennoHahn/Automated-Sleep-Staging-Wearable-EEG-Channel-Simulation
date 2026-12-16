"""Unit & Integration Tests for SHHS1 Cross-Dataset Zero-Shot & 80%-WSC Fine-Tuning Pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch
import yaml

from run_shhs1_transfer_eval import (
    build_separated_dreem_targets,
    build_wsc_targets,
    evaluate_zero_shot_dataset,
    finetune_shhs1_on_wsc_80pct,
    generate_all_transfer_figures,
    load_scratch_reference_lookup,
    load_shhs1_fold_models,
)
from src.data.preprocessing import save_preprocessed_subject
from src.evaluation.figure_style import aasm_channel_priority_key
from src.evaluation.transfer_plots import sort_transfer_dataframe
from src.models.tinysleepnet import build_tinysleepnet_from_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestShhs1TransferAndGuidelines(unittest.TestCase):
    def test_aasm_channel_priority_ordering(self) -> None:
        """Verify strict AASM clinical priority order: Frontal -> Central -> Occipital -> Midline -> Wearable."""
        expected_sequence = [
            "C4-A1 + C3-A2",
            "F4-M1", "F3-M2",
            "C4-M1", "C4-A1", "C3-M2", "C3-A2",
            "O2-M1", "O1-M2",
            "Fz-M2", "Cz-M2", "Pz-M2",
            "FP2-M1", "FP1-M2",
            "F4-O2", "F3-O1", "FP2-O2", "FP1-O1",
            "F3-F4",
            "FP2-F4", "FP1-F3",
        ]
        ranks = [aasm_channel_priority_key(ch) for ch in expected_sequence]
        self.assertEqual(ranks, sorted(ranks))

    def test_separated_dreem_targets_no_cohort_mixing(self) -> None:
        """Verify DOD-H (12 ch) and DOD-O (8 ch) are strictly separated, including all 5 shared channels."""
        targets = build_separated_dreem_targets()
        self.assertEqual(len(targets), 20)

        dodh = [t for t in targets if t["target_group"] == "dod-h"]
        dodo = [t for t in targets if t["target_group"] == "dod-o"]
        self.assertEqual(len(dodh), 12)
        self.assertEqual(len(dodo), 8)
        self.assertTrue(all(t["subject_prefix"] == "dodh_" for t in dodh))
        self.assertTrue(all(t["subject_prefix"] == "dodo_" for t in dodo))

        self.assertEqual([t["channel"] for t in dodh[:3]], ["F4-M1", "F3-M2", "C3-M2"])
        self.assertEqual([t["channel"] for t in dodo[:5]], ["F3-M2", "C4-M1", "C3-M2", "O2-M1", "O1-M2"])

    def test_scratch_reference_lookup_covers_all_27_targets(self) -> None:
        """Verify existing results/ provide separated scratch baselines for all 7 WSC + 12 DOD-H + 8 DOD-O targets."""
        lookup = load_scratch_reference_lookup(PROJECT_ROOT / "results")
        for t in build_separated_dreem_targets():
            self.assertIn((t["target_group"], t["channel"].upper()), lookup)
        for t in build_wsc_targets(PROJECT_ROOT / "configs" / "ablation_channels.yaml"):
            if t["channel"].upper() in {"F3-M2", "C3-M2", "O2-M1", "O1-M2", "FZ-M2", "CZ-M2", "PZ-M2"}:
                self.assertIn((t["target_group"], t["channel"].upper()), lookup)

    def test_end_to_end_zeroshot_figures_and_wsc_80pct_finetuning(self) -> None:
        """Verify zero-shot evaluation, figure creation, and 80%-WSC fine-tuning on synthetic data."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rng = np.random.default_rng(123)
            shhs_dir = tmp_path / "shhs1"
            wsc_proc = tmp_path / "proc" / "wsc"
            dreem_proc = tmp_path / "proc" / "dreem"
            splits_dir = tmp_path / "splits"
            out_zs = tmp_path / "out_zs"
            out_ft = tmp_path / "out_ft"
            for d in (wsc_proc, dreem_proc, splits_dir):
                d.mkdir(parents=True)

            base_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "wsc_config.yaml").read_text(encoding="utf-8"))
            base_cfg["training"]["device"] = "cpu"
            base_cfg["training"]["batch_size"] = 4

            for src in ("single_eeg_c4", "single_eeg_c3"):
                cdir = shhs_dir / "checkpoints" / src
                cdir.mkdir(parents=True)
                for f_i in range(2):
                    m = build_tinysleepnet_from_config(base_cfg, in_channels=1, use_context_override=True)
                    torch.save(
                        m.get_checkpoint_payload(extra_metadata={"fold": f_i}),
                        cdir / f"{src}_fold{f_i:02d}.pt",
                    )

            def make_subj(folder: Path, sid: str, chs: list[str]) -> None:
                epochs = rng.normal(0.0, 1.0, size=(24, len(chs), 3000)).astype(np.float32)
                labels = np.array([i % 5 for i in range(24)], dtype=np.int64)
                save_preprocessed_subject(
                    {
                        "subject_id": sid,
                        "epochs": epochs,
                        "labels": labels,
                        "valid_epoch_indices": np.arange(24, dtype=np.int64),
                        "channel_names": chs,
                        "fs": 100,
                        "epoch_sec": 30.0,
                        "normalization": "zscore_per_recording",
                        "is_normalized": True,
                        "storage_dtype": "float16",
                    },
                    out_dir=folder,
                )

            wsc_sids = [f"wsc-10{i}-visit3" for i in range(6)]
            for s in wsc_sids:
                make_subj(wsc_proc, s, ["F3-M2", "C3-M2"])

            for i in range(3):
                make_subj(dreem_proc, f"dodh_{i}", ["F4-M1", "F3-M2", "F4-O2", "F3-F4"])
                make_subj(dreem_proc, f"dodo_{i}", ["F3-M2", "C4-M1", "F4-O2"])

            wsc_splits_path = splits_dir / "wsc_splits.json"
            wsc_splits_path.write_text(json.dumps({"splits": [
                {"fold": 0, "train": wsc_sids[:4], "val": [wsc_sids[4]], "test": [wsc_sids[5]]},
                {"fold": 1, "train": wsc_sids[2:], "val": [wsc_sids[0]], "test": [wsc_sids[1]]},
            ]}), encoding="utf-8")

            dreem_splits_path = splits_dir / "dreem_splits.json"
            dreem_splits_path.write_text(json.dumps({"splits": [
                {"fold": 0, "train": ["dodh_0", "dodo_0"], "val": ["dodh_1", "dodo_1"], "test": ["dodh_2", "dodo_2"]},
                {"fold": 1, "train": ["dodh_1", "dodo_1"], "val": ["dodh_2", "dodo_2"], "test": ["dodh_0", "dodo_0"]},
            ]}), encoding="utf-8")

            device = torch.device("cpu")
            models = load_shhs1_fold_models(shhs_dir, ["single_eeg_c4", "single_eeg_c3"], base_cfg, device)
            lookup = load_scratch_reference_lookup(PROJECT_ROOT / "results")

            r_wsc, b_wsc = evaluate_zero_shot_dataset(
                "wsc", wsc_proc, wsc_splits_path,
                build_wsc_targets(PROJECT_ROOT / "configs" / "ablation_channels.yaml", "wsc_f3_m2,wsc_c3_m2"),
                models, lookup, device, min_subjects=2,
            )
            r_drm, b_drm = evaluate_zero_shot_dataset(
                "dreem", dreem_proc, dreem_splits_path,
                build_separated_dreem_targets(),
                models, lookup, device, min_subjects=2,
            )
            df = sort_transfer_dataframe(pd.DataFrame(r_wsc + r_drm))
            self.assertFalse(df.empty)
            self.assertEqual(set(df["Target_Group"].unique()), {"wsc_core", "dod-h", "dod-o"})
            self.assertFalse(df["Ensemble_Macro_F1"].isna().any())

            figs = generate_all_transfer_figures(df, {**b_wsc, **b_drm}, out_zs)
            self.assertEqual(len(figs), 9)
            self.assertTrue(all(p.exists() and p.stat().st_size > 10_000 for p in figs))

            wsc_cfg_tmp = tmp_path / "wsc_cfg.yaml"
            base_cfg["paths"]["processed_dir"] = str(wsc_proc)
            base_cfg["paths"]["splits_dir"] = str(splits_dir)
            base_cfg["paths"]["splits_filename"] = "wsc_splits.json"
            wsc_cfg_tmp.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

            ft_df = finetune_shhs1_on_wsc_80pct(
                shhs1_results_dir=shhs_dir,
                wsc_config_path=wsc_cfg_tmp,
                source_model="single_eeg_c4",
                wsc_targets=build_wsc_targets(PROJECT_ROOT / "configs" / "ablation_channels.yaml", "wsc_f3_m2"),
                out_dir=out_ft,
                ft_mode="head_only",
                ft_lr=1e-4,
                max_epochs=2,
                patience=2,
                max_folds=2,
            )
            self.assertEqual(len(ft_df), 1)
            self.assertFalse(ft_df["Finetuned_Macro_F1_Mean"].isna().any())


if __name__ == "__main__":
    unittest.main()
