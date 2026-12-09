"""End-to-End Pipeline Runner for Wisconsin Sleep Cohort (WSC, NSRR harmonized/).

Supports NSRR healthy-cohort selection (`nsrr_ahi_hp4u_aasm15 < 5.0`, latest visit per
unique subject), streaming EDF + `.annot` download & 100 Hz `.npz` preprocessing,
visit-stratified subject-grouped 10-fold CV splits, TinySleepNet training across WSC
singular EEG channel configurations (`core` and `extended`), and standardized evaluation.

Usage examples:
    python run_wsc_training.py --dry-run
    python run_wsc_training.py --preprocess-only
    python run_wsc_training.py --channels core
    python run_wsc_training.py --channels all
    python run_wsc_training.py --channels wsc_c3_m2,wsc_f3_m2,O2-M1
    python run_wsc_training.py --eval-only --channels all
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

# Enable expandable CUDA memory segments to mitigate fragmentation on GPU
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyedflib
import yaml

from src.data.channel_sim import is_channel_config_compatible, load_ablation_configs
from src.data.dataset import load_subject_records_from_dir
from src.data.dreem import filter_splits_for_subjects
from src.data.wsc import (
    ensure_wsc_cv_splits,
    ensure_wsc_metadata_csv,
    generate_wsc_cv_splits,
    preprocess_all_wsc_recordings,
    select_wsc_cohort,
)
from src.evaluation.clinical_sleep import (
    plot_bland_altman_grid,
    plot_hypnogram_comparison,
)
from src.evaluation.metrics import (
    metrics_summary_to_dataframe,
    plot_normalized_confusion_matrix,
)
from src.training.trainer import (
    get_device_description,
    get_experiment_results_dir,
    load_saved_ablation_results,
    resolve_device,
    run_cross_validation_for_config,
)


def _create_synthetic_wsc_dataset(
    raw_dir: Path,
    metadata_csv: Path,
    n_subjects: int = 6,
    n_epochs: int = 45,
    fs: float = 128.0,
) -> None:
    """Create tiny valid harmonized WSC `.edf`, `.annot`, and CSV files for offline `--dry-run`."""
    rng = np.random.default_rng(2026)
    n_samples = int(round(n_epochs * 30.0 * fs))
    t = np.arange(n_samples, dtype=np.float64) / fs
    harm_dir = raw_dir / "harmonized"
    harm_dir.mkdir(parents=True, exist_ok=True)
    metadata_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    # Mix visit1 (C3_M2, O2_M1) and visit3/visit4 (F3_M2, C3_M2, O1_M2, Fz_M2)
    visit_montages = [
        (1, ["C3_M2", "O2_M1", "LOC", "ROC", "ECG"], "gamma"),
        (1, ["C3_M2", "O2_M1", "LOC", "ROC", "ECG"], "gamma"),
        (2, ["C3_M2", "O2_M1", "LOC", "ROC", "ECG"], "gamma"),
        (3, ["F3_M2", "C3_M2", "O1_M2", "LOC", "ROC", "ECG"], "twin"),
        (3, ["F3_M2", "C3_M2", "O1_M2", "LOC", "ROC", "ECG"], "twin"),
        (4, ["F3_M2", "Fz_M2", "Cz_M2", "C3_M2", "O1_M2", "LOC", "ROC"], "twin"),
    ]

    for idx in range(n_subjects):
        nsrrid = 90001 + idx
        visit, ch_labels, fmt = visit_montages[idx % len(visit_montages)]
        sid = f"wsc-{nsrrid}-visit{visit}"
        edf_path = harm_dir / f"{sid}.edf"
        annot_path = harm_dir / f"{sid}.annot"

        writer = pyedflib.EdfWriter(str(edf_path), len(ch_labels), file_type=pyedflib.FILETYPE_EDFPLUS)
        try:
            headers = [
                {
                    "label": lbl,
                    "dimension": "uV",
                    "sample_frequency": int(fs),
                    "physical_min": -500.0,
                    "physical_max": 500.0,
                    "digital_min": -32768,
                    "digital_max": 32767,
                    "transducer": "",
                    "prefilter": "",
                }
                for lbl in ch_labels
            ]
            writer.setSignalHeaders(headers)
            signals = []
            for c_idx, _ in enumerate(ch_labels):
                sig = (
                    35.0 * np.sin(2.0 * np.pi * (8.0 + 0.5 * c_idx) * t)
                    + 5.0 * np.sin(2.0 * np.pi * 60.0 * t)
                    + rng.normal(0.0, 6.0, size=n_samples)
                )
                signals.append(np.clip(sig, -450.0, 450.0))
            writer.writeSamples(signals)
        finally:
            writer.close()

        stage_tokens = ["W", "N1", "N2", "N3", "R"]
        hyp_tokens = [stage_tokens[e % 5] for e in range(n_epochs)]
        hyp_tokens[-1] = "?"

        lines = ["class\tinstance\tchannel\tstart\tstop\tmeta"]
        lines.append("pos5_supine\t.\t.\t1.000\t1200.000\t.")
        if fmt == "gamma":
            for ep_i, tok in enumerate(hyp_tokens):
                lines.append(f"{tok}\t.\t.\t{ep_i * 30.0:.3f}\t{(ep_i + 1) * 30.0:.3f}\t.")
        else:
            # Multi-epoch run-length spans interleaved with respiratory events
            lines.append("W\t.\t.\t0.000\t90.000\t.")
            lines.append("N1\t.\t.\t90.000\t240.000\t.")
            lines.append("hypopnea\t.\t.\t100.000\t125.000\tdesat=91.0")
            lines.append("N2\t.\t.\t240.000\t660.000\t.")
            lines.append("N3\t.\t.\t660.000\t1020.000\t.")
            lines.append("R\t.\t.\t1020.000\t1320.000\t.")
            lines.append(f"?\t.\t.\t1320.000\t{n_epochs * 30.0:.3f}\t.")
        annot_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        rows.append(
            {
                "nsrrid": nsrrid,
                "nsrr_visit": visit,
                "wsc_vst": visit,
                "nsrr_age": 50 + idx,
                "nsrr_sex": "female" if idx % 2 else "male",
                "nsrr_bmi": 25.0,
                "nsrr_ahi_hp4u_aasm15": 1.2 + 0.3 * idx,
                "nsrr_ahi_hp3u": 2.5,
                "nsrr_tst_f1": n_epochs * 0.5,
                "nsrr_ttleffsp_f1": 85.0,
                "nsrr_file_prefix": f"wsc-visit{visit}-{nsrrid}",
            }
        )

    pd.DataFrame(rows).to_csv(metadata_csv, index=False)


def select_wsc_channel_configs(
    all_wsc_configs: dict[str, dict[str, Any]],
    selector: str | None,
) -> dict[str, dict[str, Any]]:
    """Filter `wsc_configs` by scope (`all`, `core`, `extended`) or explicit config/channel names."""
    if selector is None or selector.strip().lower() == "all":
        return dict(all_wsc_configs)

    sel_lower = selector.strip().lower()
    if sel_lower in {"core", "extended"}:
        selected = {
            k: v for k, v in all_wsc_configs.items() if v.get("cohort_scope") == sel_lower
        }
        if not selected:
            raise ValueError(f"No WSC configs matched scope '{selector}'.")
        return selected

    requested_tokens = [tok.strip() for tok in selector.split(",") if tok.strip()]
    selected = {}
    for tok in requested_tokens:
        if tok in all_wsc_configs:
            selected[tok] = all_wsc_configs[tok]
            continue
        tok_canon = tok.upper().replace("_", "-")
        matched = [
            (k, v)
            for k, v in all_wsc_configs.items()
            if any(
                str(ch.get("name", "")).upper().replace("_", "-") == tok_canon
                for ch in v.get("channels", [])
            )
        ]
        if not matched:
            available = ", ".join(all_wsc_configs.keys())
            raise ValueError(
                f"Unknown WSC config/channel '{tok}'. Available configs: {available}"
            )
        for k, v in matched:
            selected[k] = v
    return selected


def _export_wsc_evaluation_artifacts(
    results_dir: Path,
    selected_configs: dict[str, dict[str, Any]],
    ablation_results: dict[str, dict[str, Any]],
    ablation_summaries: dict[str, dict[str, Any]],
    compat_counts: dict[str, int],
    epoch_sec: float = 30.0,
) -> pd.DataFrame:
    """Save summary CSV, confusion matrices, Bland-Altman grids, and hypnograms."""
    df = metrics_summary_to_dataframe(ablation_summaries)
    if not df.empty:
        df.insert(
            1,
            "Cohort_Scope",
            [selected_configs.get(c, {}).get("cohort_scope", "") for c in df["Config"]],
        )
        df.insert(
            2,
            "Channel",
            [
                "+".join(
                    str(ch.get("name", "")) for ch in selected_configs.get(c, {}).get("channels", [])
                )
                for c in df["Config"]
            ],
        )
        df.insert(
            3,
            "N_Subjects",
            [compat_counts.get(c, 0) for c in df["Config"]],
        )
        df.to_csv(results_dir / "ablation_summary_10fold.csv", index=False)

    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for cfg_name, bundle in ablation_results.items():
        summ = bundle.get("aggregated_metrics", {})
        if not summ:
            continue
        mean_cm = np.asarray(summ["mean_confusion_matrix_norm"], dtype=np.float64)
        std_cm = np.asarray(summ["std_confusion_matrix_norm"], dtype=np.float64)
        cm_fig = plot_normalized_confusion_matrix(
            mean_norm_cm=mean_cm,
            std_norm_cm=std_cm,
            title=f"WSC Confusion Matrix — {cfg_name}",
            save_path=fig_dir / f"cm_{cfg_name}.png",
        )
        plt.close(cm_fig)

        pooled_subj: list[dict[str, Any]] = []
        for fd in bundle.get("folds", []):
            pooled_subj.extend(fd.get("test_per_subject", []))
        if pooled_subj:
            ba_fig = plot_bland_altman_grid(
                pooled_subj,
                epoch_sec=epoch_sec,
                title=f"WSC Bland-Altman — {cfg_name}",
                save_path=fig_dir / f"bland_altman_{cfg_name}.png",
            )
            plt.close(ba_fig)
            first_sub = pooled_subj[0]
            hyp_fig = plot_hypnogram_comparison(
                y_true=first_sub["y_true"],
                y_pred=first_sub["y_pred"],
                subject_id=str(first_sub.get("subject_id", "Subject")),
                config_name=cfg_name,
                epoch_sec=epoch_sec,
                save_path=fig_dir / f"hypnogram_{cfg_name}.png",
            )
            plt.close(hyp_fig)

    return df


def _resolve_wsc_paths(
    base_cfg: dict[str, Any],
    root_dir: Path,
) -> tuple[Path, Path, Path, Path, Path, Path]:
    paths = base_cfg.get("paths", {})
    raw_dir = Path(paths.get("raw_dir", "data/raw/wsc"))
    if not raw_dir.is_absolute():
        raw_dir = root_dir / raw_dir
    meta_csv = Path(paths.get("metadata_csv", "Dataset_Information/wsc-harmonized-dataset-0.10.0.csv"))
    if not meta_csv.is_absolute():
        meta_csv = root_dir / meta_csv
    processed_dir = Path(paths.get("processed_dir", "data/processed/wsc"))
    if not processed_dir.is_absolute():
        processed_dir = root_dir / processed_dir
    splits_dir = Path(paths.get("splits_dir", "data/splits"))
    if not splits_dir.is_absolute():
        splits_dir = root_dir / splits_dir
    splits_path = splits_dir / str(paths.get("splits_filename", "wsc_healthy_10fold_splits.json"))
    manifest_path = splits_dir / str(paths.get("cohort_manifest_filename", "wsc_selected_cohort.csv"))
    return raw_dir, meta_csv, processed_dir, splits_path, manifest_path, root_dir


def run_wsc_pipeline(args: argparse.Namespace) -> tuple[Path, pd.DataFrame]:
    config_path = PROJECT_ROOT / args.config
    ablation_path = PROJECT_ROOT / args.ablation_config

    with open(config_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    all_wsc_cfgs = load_ablation_configs(ablation_path, section="wsc_configs")
    selected_cfgs = select_wsc_channel_configs(all_wsc_cfgs, args.channels)

    use_context_override = False if args.no_context else None
    max_epochs_override = args.max_epochs
    max_folds_override = args.max_folds
    dry_cfg = base_cfg.get("training", {}).get("dry_run", {})

    real_proc = PROJECT_ROOT / base_cfg.get("paths", {}).get("processed_dir", "data/processed/wsc")
    real_edf = PROJECT_ROOT / base_cfg.get("paths", {}).get("edf_dir", "data/raw/wsc/harmonized")
    has_real_proc = real_proc.exists() and any(real_proc.glob("*.npz"))
    has_real_raw = real_edf.exists() and any(real_edf.glob("*.edf"))

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if args.dry_run and not args.nsrr_token and not has_real_proc and not has_real_raw:
        temp_ctx = tempfile.TemporaryDirectory(prefix="wsc_dryrun_")
        temp_root = Path(temp_ctx.name)
        temp_raw = temp_root / "raw"
        temp_meta = temp_root / "metadata" / "wsc-harmonized-dataset-0.10.0.csv"
        _create_synthetic_wsc_dataset(
            raw_dir=temp_raw,
            metadata_csv=temp_meta,
            n_subjects=max(6, int(dry_cfg.get("n_subjects", 6))),
            n_epochs=45,
        )
        base_cfg = dict(base_cfg)
        base_cfg["paths"] = {
            **base_cfg.get("paths", {}),
            "raw_dir": str(temp_raw),
            "edf_dir": str(temp_raw / "harmonized"),
            "annotation_dir": str(temp_raw / "harmonized"),
            "metadata_csv": str(temp_meta),
            "processed_dir": str(temp_root / "processed"),
            "splits_dir": str(temp_root / "splits"),
            "results_dir": str(temp_root / "results"),
        }
        active_root = temp_root
    else:
        active_root = PROJECT_ROOT

    try:
        _, meta_csv, processed_dir, splits_path, manifest_path, cfg_root = _resolve_wsc_paths(
            base_cfg, active_root
        )

        if args.dry_run:
            if max_epochs_override is None:
                max_epochs_override = int(dry_cfg.get("epochs", 2))
            if max_folds_override is None:
                max_folds_override = 2
            print(
                f"[DRY-RUN] epochs={max_epochs_override}, folds={max_folds_override}"
                + (" (synthetic offline WSC harmonized EDF + annot)" if temp_ctx else " (real WSC dataset)")
            )

        if not meta_csv.exists():
            meta_csv = ensure_wsc_metadata_csv(
                config=base_cfg,
                nsrr_token=args.nsrr_token,
                root_dir=cfg_root,
            )

        target_subject_ids, cohort_df = select_wsc_cohort(
            metadata_csv=meta_csv,
            config=base_cfg,
            save_csv_path=manifest_path,
        )
        prep_limit = args.limit
        if args.dry_run and prep_limit is None and temp_ctx is None:
            prep_limit = int(dry_cfg.get("n_subjects", 6))
        if prep_limit is not None:
            target_subject_ids = target_subject_ids[: int(prep_limit)]

        print(
            f"[Step 1] WSC cohort selected: {len(target_subject_ids)} target nights "
            f"(unique nsrrid={cohort_df['nsrrid'].nunique() if 'nsrrid' in cohort_df.columns else len(target_subject_ids)})"
        )

        prep_needed = args.preprocess_only or args.overwrite_prep or any(
            not (processed_dir / f"{sid}.npz").exists() for sid in target_subject_ids
        )
        if not args.eval_only and prep_needed:
            print(f"[Step 2] Downloading/preprocessing WSC EDF + .annot into {processed_dir}...")
            preprocess_all_wsc_recordings(
                config=base_cfg,
                subject_ids=target_subject_ids,
                nsrr_token=args.nsrr_token,
                overwrite=args.overwrite_prep,
                limit=prep_limit,
                workers=args.workers,
                root_dir=cfg_root,
                verbose=True,
            )

        if args.preprocess_only:
            npz_count = len(list(processed_dir.glob("*.npz")))
            print(f"[Done] Preprocessing complete: {npz_count} .npz files in {processed_dir}.")
            return processed_dir, pd.DataFrame()

        all_records = load_subject_records_from_dir(
            processed_dir,
            subject_ids=target_subject_ids,
            lazy=None,
            required_channels=None,
        )
        if not all_records:
            raise FileNotFoundError(f"No preprocessed WSC .npz files found in {processed_dir}.")

        loaded_ids = [str(r["subject_id"]) for r in all_records]
        ch_freq: dict[str, int] = {}
        for r in all_records:
            for ch in r.get("channel_names", []):
                ch_freq[ch] = ch_freq.get(ch, 0) + 1
        print(f"[Step 3] Loaded {len(all_records)} WSC subjects. EEG availability: {dict(sorted(ch_freq.items()))}")

        cv_cfg = base_cfg.get("cv", {})
        seed = int(base_cfg.get("seed", 42))
        n_folds = int(cv_cfg.get("n_folds", 10))
        master_splits = ensure_wsc_cv_splits(
            subject_ids=loaded_ids,
            split_path=splits_path,
            n_folds=n_folds,
            seed=seed,
        )

        results_dir = get_experiment_results_dir(
            root_dir=cfg_root,
            base_config=base_cfg,
            n_subjects=len(all_records),
            use_context=use_context_override,
            class_weight_mode=args.class_weights,
            batch_size=args.batch_size,
            max_epochs=max_epochs_override,
            early_stopping_patience=args.early_stopping_patience,
        )
        results_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Step 4] Results directory: {results_dir}")
        print(f"[Device] {get_device_description(resolve_device(base_cfg.get('training', {}).get('device', 'auto')))}")

        default_min_subj = int(base_cfg.get("cohort_filter", {}).get("min_subjects_per_config", 20))
        min_subjects = int(args.min_subjects if args.min_subjects is not None else (3 if args.dry_run else default_min_subj))

        compat_counts: dict[str, int] = {}
        ablation_results: dict[str, dict[str, Any]] = {}
        ablation_summaries: dict[str, dict[str, Any]] = {}

        if args.eval_only:
            ablation_results, ablation_summaries = load_saved_ablation_results(
                results_dir=results_dir,
                config_names=list(selected_cfgs.keys()),
            )
            for cfg_name, cfg_spec in selected_cfgs.items():
                compat = [r for r in all_records if is_channel_config_compatible(r["channel_names"], cfg_spec)]
                compat_counts[cfg_name] = len(compat)
        else:
            for idx, (cfg_name, cfg_spec) in enumerate(selected_cfgs.items(), start=1):
                compat_recs = [
                    r for r in all_records if is_channel_config_compatible(r["channel_names"], cfg_spec)
                ]
                compat_counts[cfg_name] = len(compat_recs)
                if len(compat_recs) < max(3, min_subjects):
                    print(
                        f"  [Skip] {cfg_name}: only {len(compat_recs)} compatible subjects "
                        f"(min_subjects={max(3, min_subjects)})."
                    )
                    continue

                compat_ids = {str(r["subject_id"]) for r in compat_recs}
                cfg_splits = filter_splits_for_subjects(master_splits, compat_ids)
                if len(cfg_splits) < min(n_folds, len(compat_ids)) and len(compat_ids) >= 3:
                    cfg_splits = generate_wsc_cv_splits(
                        subject_ids=sorted(compat_ids),
                        n_folds=min(n_folds, len(compat_ids)),
                        seed=seed,
                        save_path=None,
                    )
                elif not cfg_splits:
                    cfg_splits = generate_wsc_cv_splits(
                        subject_ids=sorted(compat_ids),
                        n_folds=min(n_folds, len(compat_ids)),
                        seed=seed,
                        save_path=None,
                    )

                print(
                    f"\n[{idx}/{len(selected_cfgs)}] {cfg_name}: {cfg_spec.get('description', '')} "
                    f"(N={len(compat_recs)}, folds={len(cfg_splits)})"
                )
                bundle = run_cross_validation_for_config(
                    all_records=compat_recs,
                    splits=cfg_splits,
                    channel_config=cfg_spec,
                    base_config=base_cfg,
                    config_name=cfg_name,
                    use_context_override=use_context_override,
                    max_epochs_override=max_epochs_override,
                    class_weight_mode_override=args.class_weights,
                    batch_size_override=args.batch_size,
                    early_stopping_patience_override=args.early_stopping_patience,
                    max_folds=max_folds_override,
                    results_dir=results_dir,
                    resume=True,
                    force_retrain=args.force_retrain,
                    verbose=True,
                )
                ablation_results[cfg_name] = bundle
                ablation_summaries[cfg_name] = bundle["aggregated_metrics"]

        epoch_sec = float(base_cfg.get("preprocessing", {}).get("epoch_sec", 30.0))
        summary_df = _export_wsc_evaluation_artifacts(
            results_dir=results_dir,
            selected_configs=selected_cfgs,
            ablation_results=ablation_results,
            ablation_summaries=ablation_summaries,
            compat_counts=compat_counts,
            epoch_sec=epoch_sec,
        )
        if not summary_df.empty:
            print("\n=== WSC Singular EEG Summary ===")
            print(summary_df.to_string(index=False))

        return results_dir, summary_df
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download, preprocess, train, and evaluate TinySleepNet on Wisconsin Sleep Cohort (WSC) singular EEG channels."
    )
    parser.add_argument("--config", type=str, default="configs/wsc_config.yaml")
    parser.add_argument("--ablation-config", type=str, default="configs/ablation_channels.yaml")
    parser.add_argument("--nsrr-token", type=str, default=None, help="NSRR API token (or use NSRR_TOKEN env / .nsrr_token).")
    parser.add_argument("--preprocess-only", action="store_true", help="Only download and preprocess .edf + .annot into .npz.")
    parser.add_argument("--overwrite-prep", action="store_true", help="Re-preprocess even if .npz caches exist.")
    parser.add_argument("--workers", type=int, default=None, help="Concurrent download/preprocess workers (default 4).")
    parser.add_argument(
        "--channels",
        type=str,
        default="all",
        help="Which WSC configs to run: 'all', 'core', 'extended', or comma-separated names.",
    )
    parser.add_argument("--min-subjects", type=int, default=None, help="Minimum compatible subjects required to train a config (default 20).")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of cohort visits/subjects.")
    parser.add_argument("--dry-run", action="store_true", help="Fast 2-epoch, 2-fold smoke run (uses synthetic harmonized EDF+annot if no local data exists).")
    parser.add_argument("--no-context", action="store_true", help="Disable BiLSTM temporal sequence context.")
    parser.add_argument("--class-weights", type=str, default=None, help="Override class weights: 'sqrt', 'tinysleepnet', 'balanced', 'false'.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training batch size.")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override max training epochs.")
    parser.add_argument("--early-stopping-patience", type=int, default=None, help="Override early stopping patience.")
    parser.add_argument("--max-folds", type=int, default=None, help="Override number of CV folds to execute.")
    parser.add_argument("--force-retrain", action="store_true", help="Ignore cached fold JSONs/checkpoints and retrain.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and aggregate saved metrics_*.json in results_dir.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_wsc_pipeline(args)


if __name__ == "__main__":
    main()
