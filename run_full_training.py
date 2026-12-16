"""Standalone CLI runner for Full SHHS1 Cohort Download, Preprocessing & 10-Fold CV Training.

Executes the exact same pipeline as `phase1_pipeline.ipynb` (Steps 1, 4, and 5) so that
multi-hour runs on the NVIDIA DGX Spark can also be executed inside `tmux` or `nohup`
without depending on an active browser connection. All per-fold JSONs, checkpoints,
and summary tables are saved to the exact same `results/<run_dir>/` folder read by
`phase1_pipeline.ipynb`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import ssl
import sys
import tempfile
from typing import Any
import yaml

# Enable expandable CUDA memory segments to mitigate fragmentation on GPU
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Ensure HTTPS downloads from sleepdata.org succeed even if the machine's local OpenSSL CA bundle is incomplete
ssl._create_default_https_context = ssl._create_unverified_context
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing import (
    select_shhs_cohort,
    download_and_preprocess_shhs_cohort,
)
from src.data.channel_sim import (
    load_ablation_configs,
    is_channel_config_compatible,
)
from src.data.dataset import (
    ensure_subject_cv_splits,
    load_subject_records_from_dir,
)
from src.training.trainer import (
    run_cross_validation_for_config,
    get_experiment_results_dir,
    load_saved_ablation_results,
    resolve_device,
    get_device_description,
)
from src.evaluation.metrics import (
    metrics_summary_to_dataframe,
    plot_normalized_confusion_matrix,
)
from src.evaluation.clinical_sleep import (
    plot_bland_altman_grid,
    plot_hypnogram_comparison,
)

CONFIG_ALIASES: dict[str, str] = {
    "c3": "single_eeg_c3",
    "c3-a2": "single_eeg_c3",
    "c3_a2": "single_eeg_c3",
    "c4": "single_eeg_c4",
    "c4-a1": "single_eeg_c4",
    "c4_a1": "single_eeg_c4",
    "dual": "dual_eeg",
}


def resolve_shhs_config_names(
    raw_configs: list[str],
    available_configs: dict[str, Any],
) -> list[str]:
    """Normalize space- or comma-separated config names and convenient aliases."""
    resolved: list[str] = []
    seen: set[str] = set()
    for item in raw_configs:
        for token in item.split(","):
            tok = token.strip()
            if not tok:
                continue
            mapped = CONFIG_ALIASES.get(tok.lower(), tok)
            if mapped not in available_configs:
                raise KeyError(
                    f"Unknown channel config '{tok}'. Available: {list(available_configs.keys())}"
                )
            if mapped not in seen:
                resolved.append(mapped)
                seen.add(mapped)
    return resolved


def _create_synthetic_shhs_records(
    processed_dir: Path,
    n_subjects: int = 6,
    n_epochs: int = 45,
) -> list[str]:
    """Create tiny synthetic preprocessed SHHS1 `.npz` files for offline `--dry-run` verification."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    channel_names = np.array(["C4-A1", "C3-A2", "EOG(L)", "EOG(R)"])
    subject_ids: list[str] = []
    for idx in range(n_subjects):
        sid = f"shhs1-dryrun-{idx + 1:03d}"
        epochs = rng.standard_normal((n_epochs, len(channel_names), 3000)).astype(np.float16)
        labels = np.array([e % 5 for e in range(n_epochs)], dtype=np.int64)
        np.savez_compressed(
            processed_dir / f"{sid}.npz",
            subject_id=sid,
            epochs=epochs,
            labels=labels,
            valid_epoch_indices=np.arange(n_epochs, dtype=np.int64),
            channel_names=channel_names,
            fs=np.int64(100),
            epoch_sec=np.float32(30.0),
            normalization="zscore_per_recording",
            is_normalized=np.bool_(True),
        )
        subject_ids.append(sid)
    return subject_ids


def _export_shhs_evaluation_artifacts(
    results_dir: Path,
    trained_results: dict[str, dict[str, Any]],
    trained_summaries: dict[str, dict[str, Any]],
    active_cfgs: list[str],
    epoch_sec: float = 30.0,
) -> pd.DataFrame:
    """Merge with any previously saved configs in `results_dir` and export CSVs & figures."""
    saved_results, saved_summaries = load_saved_ablation_results(results_dir=results_dir)
    merged_results = {**saved_results, **trained_results}
    merged_summaries = {**saved_summaries, **trained_summaries}

    if not merged_summaries:
        return pd.DataFrame()

    # Save combined 10-fold summary CSV preserving previously trained configs (e.g. dual_eeg)
    df_ablation_summary = metrics_summary_to_dataframe(merged_summaries)
    summary_csv_path = results_dir / "ablation_summary_10fold.csv"
    df_ablation_summary.to_csv(summary_csv_path, index=False)
    print(f"\n[Step 5] Saved Summary CSV to {summary_csv_path}")
    print(df_ablation_summary.to_string(index=False))

    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Combined confusion matrix grid across all completed configs in results_dir
    all_cfg_names = list(merged_summaries.keys())
    n_cfgs = len(all_cfg_names)
    ncols = min(3, max(1, n_cfgs))
    nrows = (n_cfgs + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 5.2 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, cfg_name in enumerate(all_cfg_names):
        summ = merged_summaries[cfg_name]
        n_folds_run = merged_results.get(cfg_name, {}).get("n_folds_run", 10)
        plot_normalized_confusion_matrix(
            mean_norm_cm=np.array(summ["mean_confusion_matrix_norm"]),
            std_norm_cm=np.array(summ["std_confusion_matrix_norm"]),
            title=f"{cfg_name} (κ={summ['pooled_metrics']['kappa']:.2f}, {n_folds_run} folds)",
            ax=axes_flat[idx],
        )
    for idx in range(n_cfgs, len(axes_flat)):
        axes_flat[idx].axis("off")
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrices_grid.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Export per-config individual CM, clinical agreement CSV, hypnogram & Bland-Altman plots
    export_cfgs = [c for c in active_cfgs if c in merged_results]
    for cfg_name in export_cfgs:
        bundle = merged_results[cfg_name]
        summ = merged_summaries[cfg_name]

        cm_fig = plot_normalized_confusion_matrix(
            mean_norm_cm=np.array(summ["mean_confusion_matrix_norm"]),
            std_norm_cm=np.array(summ["std_confusion_matrix_norm"]),
            title=f"SHHS1 Confusion Matrix — {cfg_name} (κ={summ['pooled_metrics']['kappa']:.2f})",
            save_path=fig_dir / f"cm_{cfg_name}.png",
        )
        plt.close(cm_fig)

        clin_agree = bundle.get("pooled_clinical_agreement", {})
        if clin_agree:
            df_clinical = pd.DataFrame.from_dict(clin_agree, orient="index")
            df_clinical.to_csv(results_dir / f"clinical_agreement_{cfg_name}.csv")

        test_subject_records = [
            subj_rec
            for fold_out in bundle.get("folds", [])
            for subj_rec in fold_out.get("test_per_subject", [])
        ]
        if test_subject_records:
            first_test = test_subject_records[0]
            plot_hypnogram_comparison(
                y_true=first_test["y_true"],
                y_pred=first_test["y_pred"],
                subject_id=str(first_test["subject_id"]),
                config_name=cfg_name,
                epoch_sec=epoch_sec,
                save_path=fig_dir / f"hypnogram_{cfg_name}_{first_test['subject_id']}.png",
            )
            plt.close("all")
            if len(test_subject_records) >= 2:
                plot_bland_altman_grid(
                    subject_records=test_subject_records,
                    parameters=["TST_min", "SE_pct", "SOL_min", "WASO_min"],
                    epoch_sec=epoch_sec,
                    title=f"Bland-Altman Agreement — {cfg_name} (N={len(test_subject_records)} Test Nights)",
                    save_path=fig_dir / f"bland_altman_{cfg_name}.png",
                )
                plt.close("all")

    print(f"[Step 5] Saved per-config confusion matrices, clinical agreement CSVs, hypnograms & Bland-Altman plots to {fig_dir}")
    return df_ablation_summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SHHS1 Full Cohort Training Runner")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["single_eeg_c4", "single_eeg_c3"],
        help="Channel config(s) to train (default: single_eeg_c4 single_eeg_c3; supports comma-separated or aliases c3/c4/dual)",
    )
    parser.add_argument(
        "--class-weights",
        type=str,
        default="sqrt",
        help="Class weight mode: sqrt | tinysleepnet | balanced | none",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--max-epochs", type=int, default=100, help="Max epochs per fold")
    parser.add_argument(
        "--early-stopping-patience",
        "--patience",
        dest="patience",
        type=int,
        default=20,
        help="Early stopping patience in epochs (NOT number of patients)",
    )
    parser.add_argument("--max-folds", type=int, default=10, help="Number of CV folds to run")
    parser.add_argument("--no-context", action="store_true", help="Disable LSTM context (Model A)")
    parser.add_argument("--force-retrain", action="store_true", help="Ignore cached folds and retrain")
    parser.add_argument("--skip-download", action="store_true", help="Skip NSRR download/preprocessing check and load existing data/processed/*.npz directly")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and regenerate summary CSV & figures from saved metrics_*.json")
    parser.add_argument("--dry-run", action="store_true", help="Fast offline 2-epoch, 2-fold smoke run in a temporary directory")
    return parser


def run_shhs_pipeline(args: argparse.Namespace) -> tuple[Path, pd.DataFrame]:
    use_context = not args.no_context

    with open(PROJECT_ROOT / "configs/base_config.yaml", "r", encoding="utf-8") as f:
        base_config = yaml.safe_load(f)

    shhs_configs = load_ablation_configs(
        PROJECT_ROOT / "configs/ablation_channels.yaml", section="shhs_configs"
    )
    target_configs = resolve_shhs_config_names(args.configs, shhs_configs)

    max_epochs = int(args.max_epochs)
    max_folds = int(args.max_folds)
    temp_ctx: tempfile.TemporaryDirectory[str] | None = None

    try:
        if args.dry_run:
            temp_ctx = tempfile.TemporaryDirectory(prefix="shhs_dryrun_")
            active_root = Path(temp_ctx.name)
            max_epochs = min(max_epochs, int(base_config.get("training", {}).get("dry_run", {}).get("epochs", 2)))
            max_folds = min(max_folds, 2)
            base_config = dict(base_config)
            base_config["paths"] = {
                **base_config.get("paths", {}),
                "processed_dir": "data/processed",
                "splits_dir": "data/splits",
                "results_dir": "results",
            }
            selected_subject_ids = _create_synthetic_shhs_records(
                processed_dir=active_root / "data/processed",
                n_subjects=6,
                n_epochs=45,
            )
            n_cv_folds = 3
            print(f"[DRY-RUN] Created {len(selected_subject_ids)} synthetic SHHS1 subjects in {active_root} (epochs={max_epochs}, folds={max_folds})")
        else:
            active_root = PROJECT_ROOT
            n_cv_folds = int(base_config.get("cv", {}).get("n_folds", 10))
            selected_subject_ids, _ = select_shhs_cohort(base_config, root_dir=active_root)
            print(f"[Step 1] Selected {len(selected_subject_ids):,} healthy SHHS1 subjects.")

        device = resolve_device(base_config["training"]["device"])
        print("==============================================================================")
        print(f"SHHS1 Full Pipeline Runner | Device: {get_device_description(device)}")
        print(f"Configs       : {target_configs}")
        print(f"Context LSTM  : {use_context} (seq_len={base_config['model']['seq_len']})")
        print(f"Class Weights : {args.class_weights} | Batch Size: {args.batch_size}")
        print(f"Max Epochs    : {max_epochs} | Early Stopping Patience: {args.patience}")
        print("==============================================================================\n")

        if not args.dry_run and not args.eval_only and not args.skip_download:
            download_and_preprocess_shhs_cohort(
                config=base_config,
                subject_ids=selected_subject_ids,
                root_dir=active_root,
                overwrite=False,
                verbose=True,
            )

        processed_dir = active_root / base_config["paths"]["processed_dir"]
        split_file = active_root / base_config["paths"]["splits_dir"] / "shhs_10fold_splits.json"

        if args.eval_only and not args.dry_run:
            # Determine n_subjects from locked splits file if processed .npz files are not local
            import json
            if split_file.exists():
                with open(split_file, "r", encoding="utf-8") as f:
                    split_meta = json.load(f)
                n_subjects_for_dir = int(split_meta.get("n_subjects", len(selected_subject_ids)))
            else:
                n_subjects_for_dir = len(selected_subject_ids)
            results_dir = get_experiment_results_dir(
                root_dir=active_root,
                base_config=base_config,
                n_subjects=n_subjects_for_dir,
                use_context=use_context,
                class_weight_mode=args.class_weights,
                batch_size=args.batch_size,
                max_epochs=max_epochs,
                early_stopping_patience=args.patience,
            )
            print(f"[Eval-Only] Active Results Directory: {results_dir}")
            df_summary = _export_shhs_evaluation_artifacts(
                results_dir=results_dir,
                trained_results={},
                trained_summaries={},
                active_cfgs=target_configs,
                epoch_sec=float(base_config.get("preprocessing", {}).get("epoch_sec", 30.0)),
            )
            return results_dir, df_summary

        all_records = load_subject_records_from_dir(
            processed_dir,
            subject_ids=selected_subject_ids,
        )
        if not all_records:
            raise RuntimeError(f"No preprocessed subject records found in {processed_dir}.")

        total_epochs = sum(len(r["labels"]) for r in all_records)
        print(f"[Step 1] Loaded {len(all_records):,} subjects ({total_epochs:,} valid 30s epochs).\n")

        # Step 2 & 4: Ensure 10-fold subject-independent CV splits (reuses locked shhs_10fold_splits.json)
        splits = ensure_subject_cv_splits(
            subject_ids=[r["subject_id"] for r in all_records],
            split_path=split_file,
            n_folds=n_cv_folds,
            seed=int(base_config["seed"]),
        )

        results_dir = get_experiment_results_dir(
            root_dir=active_root,
            base_config=base_config,
            n_subjects=len(all_records),
            use_context=use_context,
            class_weight_mode=args.class_weights,
            batch_size=args.batch_size,
            max_epochs=max_epochs,
            early_stopping_patience=args.patience,
        )
        print(f"[Step 4] Active Results Directory: {results_dir}")

        ablation_results: dict[str, dict[str, Any]] = {}
        ablation_summaries: dict[str, dict[str, Any]] = {}

        for cfg_name in target_configs:
            cfg_spec = shhs_configs[cfg_name]
            if not is_channel_config_compatible(all_records[0]["channel_names"], cfg_spec):
                print(f"[Skipping {cfg_name}] Required channels not in {all_records[0]['channel_names']}")
                continue

            print(f"\n{'='*78}")
            print(f"Training Config: {cfg_name} ({cfg_spec['description']})")
            print(f"{'='*78}")
            res = run_cross_validation_for_config(
                all_records=all_records,
                splits=splits,
                channel_config=cfg_spec,
                base_config=base_config,
                config_name=cfg_name,
                use_context_override=use_context,
                max_epochs_override=max_epochs,
                class_weight_mode_override=args.class_weights,
                batch_size_override=args.batch_size,
                early_stopping_patience_override=args.patience,
                max_folds=max_folds,
                results_dir=results_dir,
                resume=True,
                force_retrain=args.force_retrain,
                verbose=True,
            )
            ablation_results[cfg_name] = res
            ablation_summaries[cfg_name] = res["aggregated_metrics"]

        df_summary = _export_shhs_evaluation_artifacts(
            results_dir=results_dir,
            trained_results=ablation_results,
            trained_summaries=ablation_summaries,
            active_cfgs=target_configs,
            epoch_sec=float(base_config.get("preprocessing", {}).get("epoch_sec", 30.0)),
        )
        return results_dir, df_summary
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_shhs_pipeline(args)


if __name__ == "__main__":
    main()
