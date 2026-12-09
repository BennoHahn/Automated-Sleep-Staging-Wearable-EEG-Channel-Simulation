"""Unit and integration tests for Wisconsin Sleep Cohort (WSC) pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyedflib
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_wsc_training import run_wsc_pipeline, select_wsc_channel_configs
from src.data.channel_sim import (
    apply_channel_config,
    is_channel_config_compatible,
    load_ablation_configs,
)
from src.data.dreem import filter_splits_for_subjects
from src.data.preprocessing import save_preprocessed_subject, load_preprocessed_subject
from src.data.wsc import (
    WSC_ALL_CONFIGURED_EEG_CHANNELS,
    WSC_CORE_EEG_CHANNELS,
    WSC_EXTENDED_EEG_CHANNELS,
    ensure_wsc_cv_splits,
    parse_wsc_harmonized_annot,
    preprocess_wsc_subject,
    select_wsc_cohort,
)
from src.training.trainer import get_experiment_results_dir


def _write_synthetic_wsc_edf(
    edf_path: Path,
    labels: list[str],
    n_epochs: int = 12,
    fs: int = 128,
    phys_dim: str = "uV",
    scale: float = 1.0,
    seed: int = 0,
) -> None:
    edf_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_samples = int(round(n_epochs * 30 * fs))
    t = np.arange(n_samples, dtype=np.float64) / fs

    writer = pyedflib.EdfWriter(str(edf_path), len(labels), file_type=pyedflib.FILETYPE_EDFPLUS)
    try:
        headers = [
            {
                "label": lbl,
                "dimension": phys_dim,
                "sample_frequency": fs,
                "physical_min": -500.0 * scale,
                "physical_max": 500.0 * scale,
                "digital_min": -32768,
                "digital_max": 32767,
                "transducer": "",
                "prefilter": "",
            }
            for lbl in labels
        ]
        writer.setSignalHeaders(headers)
        traces = []
        for idx, _ in enumerate(labels):
            wave = (
                25.0 * np.sin(2.0 * np.pi * (8.0 + idx) * t)
                + rng.normal(0.0, 5.0, size=n_samples)
            ) * scale
            traces.append(np.clip(wave, -450.0 * scale, 450.0 * scale))
        writer.writeSamples(traces)
    finally:
        writer.close()


class TestWSCPipeline(unittest.TestCase):
    def setUp(self) -> None:
        with open(PROJECT_ROOT / "configs" / "wsc_config.yaml", "r", encoding="utf-8") as f:
            self.wsc_cfg = yaml.safe_load(f)

    def test_wsc_configs_and_selector(self) -> None:
        cfgs = load_ablation_configs(PROJECT_ROOT / "configs" / "ablation_channels.yaml", section="wsc_configs")
        self.assertEqual(len(cfgs), 11)
        core = select_wsc_channel_configs(cfgs, "core")
        ext = select_wsc_channel_configs(cfgs, "extended")
        self.assertEqual(len(core), len(WSC_CORE_EEG_CHANNELS))
        self.assertEqual(len(ext), len(WSC_EXTENDED_EEG_CHANNELS))

        extracted = {spec["channels"][0]["name"] for spec in cfgs.values()}
        self.assertEqual(extracted, set(WSC_ALL_CONFIGURED_EEG_CHANNELS))

        by_ch = select_wsc_channel_configs(cfgs, "F3_M2,O2-M1")
        self.assertEqual(set(by_ch.keys()), {"wsc_f3_m2", "wsc_o2_m1"})

    def test_parse_gamma_and_twin_harmonized_annots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gamma = root / "gamma.annot"
            gamma.write_text(
                "class\tinstance\tchannel\tstart\tstop\tmeta\n"
                "?\t.\t.\t0.000\t30.000\t.\n"
                "pos5_supine\t.\t.\t2.000\t600.000\t.\n"
                "W\t.\t.\t30.000\t60.000\t.\n"
                "N1\t.\t.\t60.000\t90.000\t.\n"
                "N2\t.\t.\t90.000\t120.000\t.\n"
                "N3\t.\t.\t120.000\t150.000\t.\n"
                "R\t.\t.\t150.000\t180.000\t.\n",
                encoding="utf-8",
            )
            labels_g = parse_wsc_harmonized_annot(gamma)
            self.assertTrue(np.array_equal(labels_g, np.array([-1, 0, 1, 2, 3, 4], dtype=np.int64)))

            twin = root / "twin.annot"
            twin.write_text(
                "class\tinstance\tchannel\tstart\tstop\tmeta\n"
                "?\t.\t.\t0.000\t60.000\t.\n"
                "W\t.\t.\t60.000\t150.000\t.\n"
                "hypopnea\t.\t.\t95.000\t120.000\tdesat=90.1\n"
                "N2\t.\t.\t150.000\t240.000\t.\n"
                "arousal\tspontaneous\t.\t180.000\t180.000\t.\n"
                "R\t.\t.\t240.000\t300.000\t.\n",
                encoding="utf-8",
            )
            labels_t = parse_wsc_harmonized_annot(twin)
            expected = np.array([-1, -1, 0, 0, 0, 2, 2, 2, 4, 4], dtype=np.int64)
            self.assertTrue(np.array_equal(labels_t, expected))

    def test_select_wsc_cohort_healthy_latest_visit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "wsc.csv"
            df = pd.DataFrame([
                {"nsrrid": 1001, "wsc_vst": 0, "nsrr_ahi_hp4u_aasm15": 1.0, "nsrr_file_prefix": None},
                {"nsrrid": 1001, "wsc_vst": 1, "nsrr_ahi_hp4u_aasm15": 2.0, "nsrr_file_prefix": "wsc-visit1-1001"},
                {"nsrrid": 1001, "wsc_vst": 3, "nsrr_ahi_hp4u_aasm15": 3.5, "nsrr_file_prefix": "wsc-visit3-1001"},
                {"nsrrid": 1001, "wsc_vst": 4, "nsrr_ahi_hp4u_aasm15": 8.2, "nsrr_file_prefix": "wsc-visit4-1001"},
                {"nsrrid": 1002, "wsc_vst": 1, "nsrr_ahi_hp4u_aasm15": 12.0, "nsrr_file_prefix": "wsc-visit1-1002"},
                {"nsrrid": 1003, "wsc_vst": 1, "nsrr_ahi_hp4u_aasm15": 0.9, "nsrr_file_prefix": "wsc-visit1-1003"},
            ])
            df.to_csv(csv_p, index=False)

            sids, sel_df = select_wsc_cohort(csv_p, self.wsc_cfg)
            self.assertEqual(sids, ["wsc-1001-visit3", "wsc-1003-visit1"])
            self.assertEqual(len(sel_df), 2)

    def test_preprocess_edf_to_npz_and_apply_channel_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            edf_p = root / "wsc-2001-visit3.edf"
            ann_p = root / "wsc-2001-visit3.annot"
            _write_synthetic_wsc_edf(
                edf_p,
                labels=["LOC", "ROC", "F3_M2", "C3_M2", "O1_M2", "EMG", "ECG"],
                n_epochs=10,
                fs=128,
                phys_dim="uV",
                seed=5,
            )
            lines = ["class\tinstance\tchannel\tstart\tstop\tmeta"]
            stages = ["?", "W", "N1", "N2", "N3", "R", "W", "N2", "R", "?"]
            for i, tok in enumerate(stages):
                lines.append(f"{tok}\t.\t.\t{i * 30.0:.3f}\t{(i + 1) * 30.0:.3f}\t.")
            ann_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

            rec = preprocess_wsc_subject(edf_p, ann_p, "wsc-2001-visit3", self.wsc_cfg)
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertEqual(rec["channel_names"], ["F3-M2", "C3-M2", "O1-M2"])
            self.assertEqual(rec["epochs"].shape, (8, 3, 3000))
            self.assertFalse(rec["is_normalized"])

            saved_p = save_preprocessed_subject(rec, root / "processed", storage_dtype="float16")
            loaded = load_preprocessed_subject(saved_p)
            wsc_cfgs = load_ablation_configs(PROJECT_ROOT / "configs" / "ablation_channels.yaml", section="wsc_configs")

            self.assertTrue(is_channel_config_compatible(loaded["channel_names"], wsc_cfgs["wsc_f3_m2"]))
            self.assertFalse(is_channel_config_compatible(loaded["channel_names"], wsc_cfgs["wsc_o2_m1"]))

            derived_x, derived_names = apply_channel_config(loaded, wsc_cfgs["wsc_f3_m2"])
            self.assertEqual(derived_names, ["F3-M2"])
            self.assertEqual(derived_x.shape, (8, 1, 3000))
            self.assertAlmostEqual(float(np.mean(derived_x)), 0.0, places=3)
            self.assertAlmostEqual(float(np.std(derived_x)), 1.0, places=3)

    def test_wsc_subject_grouped_cv_splits_and_results_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Verify repeat visits for same nsrrid never split across train/val/test
            ids = [f"wsc-{1000 + i}-visit{(i % 4) + 1}" for i in range(40)] + [
                "wsc-1000-visit4",
                "wsc-1001-visit3",
            ]
            splits = ensure_wsc_cv_splits(ids, Path(tmp) / "wsc_splits.json", n_folds=10, seed=42)
            self.assertEqual(len(splits), 10)
            for sp in splits:
                tr_p = {s.split("-")[1] for s in sp["train"]}
                va_p = {s.split("-")[1] for s in sp["val"]}
                te_p = {s.split("-")[1] for s in sp["test"]}
                self.assertTrue(tr_p.isdisjoint(va_p))
                self.assertTrue(tr_p.isdisjoint(te_p))
                self.assertTrue(va_p.isdisjoint(te_p))

            subset = filter_splits_for_subjects(splits, [s for s in ids if "visit3" in s or "visit4" in s])
            self.assertGreaterEqual(len(subset), 5)

        wsc_dir = get_experiment_results_dir(PROJECT_ROOT, self.wsc_cfg, n_subjects=644)
        self.assertTrue(wsc_dir.name.startswith("wsc_healthy_n644_"))

    def test_end_to_end_wsc_dry_run(self) -> None:
        args = argparse.Namespace(
            config="configs/wsc_config.yaml",
            ablation_config="configs/ablation_channels.yaml",
            nsrr_token=None,
            preprocess_only=False,
            overwrite_prep=False,
            workers=1,
            channels="wsc_c3_m2,wsc_f3_m2,wsc_o2_m1",
            min_subjects=3,
            limit=None,
            dry_run=True,
            no_context=False,
            class_weights=None,
            batch_size=8,
            max_epochs=1,
            early_stopping_patience=1,
            max_folds=1,
            force_retrain=True,
            eval_only=False,
        )
        _, summary_df = run_wsc_pipeline(args)
        self.assertEqual(set(summary_df["Config"]), {"wsc_c3_m2", "wsc_f3_m2", "wsc_o2_m1"})


if __name__ == "__main__":
    unittest.main()
