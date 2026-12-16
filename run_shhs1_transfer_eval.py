"""Cross-Dataset Zero-Shot Evaluation & 80%-WSC Fine-Tuning for SHHS1 Single-Channel Models.

Evaluates pre-trained SHHS1 single-channel TinySleepNet checkpoints (`single_eeg_c4` [C4-A1]
and `single_eeg_c3` [C3-A2]) across:
1. All singular EEG configurations in the Wisconsin Sleep Cohort (WSC, 7 channels).
2. All singular EEG configurations in the Dreem Open Datasets with **healthy (`DOD-H`, N=25,
   12 channels) and OSA (`DOD-O`, N=55, 8 channels) strictly separated**, even when both
   cohorts record the same channel (`F3-M2, C3-M2, F4-O2, F3-O1, F3-F4`).

Also supports optional Stage-2 fine-tuning (`--stage finetune-wsc`) using the exact 80% train /
10% val / 10% test splits of WSC (`wsc_healthy_10fold_splits.json`), plus automatic generation
of publication-grade evaluation figures ordered by Cohort Group -> AASM Sensor Priority
(`src/evaluation/figure_style.py`, `src/evaluation/transfer_plots.py`).

Usage examples:
    # 1. Fast offline verification (synthetic data + figures):
    python run_shhs1_transfer_eval.py --dry-run

    # 2. Zero-shot evaluation of SHHS1 C4-A1 & C3-A2 on all WSC + separated DOD-H & DOD-O configs:
    python run_shhs1_transfer_eval.py

    # 3. Regenerate figures only from saved zero-shot CSV/JSON results:
    python run_shhs1_transfer_eval.py --plots-only

    # 4. Fine-tune SHHS1 models on 80% WSC train splits (10% val early stopping, 10% test eval):
    python run_shhs1_transfer_eval.py --stage finetune-wsc --sources single_eeg_c4 --wsc-channels core --ft-mode full
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from src.data.channel_sim import apply_channel_config, is_channel_config_compatible
from src.data.dataset import SleepStageDataset, load_subject_cv_splits, load_subject_records_from_dir
from src.data.dreem import (
    DODH_ONLY_EEG_CHANNELS,
    DODO_ONLY_EEG_CHANNELS,
    DREEM_SHARED_EEG_CHANNELS,
    filter_splits_for_subjects,
)
from src.data.preprocessing import save_preprocessed_subject
from src.evaluation.clinical_sleep import compute_bland_altman_agreement
from src.evaluation.figure_style import (
    apply_publication_rcparams,
    cohort_and_aasm_sort_key,
    despine_axes,
    OKABE_ITO,
    TOPOLOGY_COLORS,
    classify_channel_topology,
    is_mastoid_free_channel,
)
from src.evaluation.metrics import (
    compute_all_epoch_metrics_from_cm,
    compute_confusion_matrix,
    normalize_confusion_matrix,
)
from src.evaluation.transfer_plots import (
    plot_cohort_confusion_matrix_grid,
    plot_transfer_stage_and_delta_heatmap,
    plot_zeroshot_vs_scratch_forest,
    sort_transfer_dataframe,
)
from src.models.tinysleepnet import TinySleepNet, build_tinysleepnet_from_config
from src.training.trainer import (
    DirectMLAdam,
    _clip_grad_norm_dml_safe,
    compute_class_weights,
    evaluate_subject_list,
    get_device_description,
    resolve_device,
)
from src.training.transfer import configure_finetuning_mode


def build_separated_dreem_targets() -> list[dict[str, Any]]:
    """Build 20 cohort-separated Dreem single-channel targets (12 DOD-H + 8 DOD-O)."""
    targets: list[dict[str, Any]] = []
    dodh_channels = list(DREEM_SHARED_EEG_CHANNELS) + list(DODH_ONLY_EEG_CHANNELS)
    dodo_channels = list(DREEM_SHARED_EEG_CHANNELS) + list(DODO_ONLY_EEG_CHANNELS)

    for ch in dodh_channels:
        slug = ch.lower().replace("-", "_")
        targets.append({
            "target_config": f"dodh_{slug}",
            "target_dataset": "dreem",
            "target_group": "dod-h",
            "subject_prefix": "dodh_",
            "channel": ch,
            "mastoid": not is_mastoid_free_channel(ch),
            "channel_spec": {"channels": [{"name": ch, "op": "identity", "inputs": [ch]}]},
        })

    for ch in dodo_channels:
        slug = ch.lower().replace("-", "_")
        targets.append({
            "target_config": f"dodo_{slug}",
            "target_dataset": "dreem",
            "target_group": "dod-o",
            "subject_prefix": "dodo_",
            "channel": ch,
            "mastoid": not is_mastoid_free_channel(ch),
            "channel_spec": {"channels": [{"name": ch, "op": "identity", "inputs": [ch]}]},
        })

    targets.sort(key=lambda t: cohort_and_aasm_sort_key(t["target_group"], t["channel"]))
    return targets


def build_wsc_targets(ablation_yaml_path: Path, wsc_selector: str = "all") -> list[dict[str, Any]]:
    """Build WSC single-channel targets ordered by Cohort Group (Core -> Midline) and AASM Priority."""
    raw = yaml.safe_load(ablation_yaml_path.read_text(encoding="utf-8")) or {}
    wsc_cfgs: dict[str, dict[str, Any]] = raw.get("wsc_configs", {})

    sel = (wsc_selector or "all").strip().lower()
    targets: list[dict[str, Any]] = []
    for cfg_key, cfg in wsc_cfgs.items():
        scope = str(cfg.get("cohort_scope", "core")).lower()
        ch_list = cfg.get("channels", [])
        if len(ch_list) != 1:
            continue
        ch_name = str(ch_list[0]["name"])
        if sel in {"core", "extended"} and scope != sel:
            continue
        elif sel not in {"all", "core", "extended"}:
            wanted = {tok.strip().lower() for tok in sel.split(",") if tok.strip()}
            if cfg_key.lower() not in wanted and ch_name.lower() not in wanted:
                continue

        grp = "wsc_core" if scope == "core" else "wsc_extended"
        targets.append({
            "target_config": cfg_key,
            "target_dataset": "wsc",
            "target_group": grp,
            "subject_prefix": "",
            "channel": ch_name,
            "mastoid": bool(cfg.get("mastoid", True)),
            "channel_spec": cfg,
        })

    targets.sort(key=lambda t: cohort_and_aasm_sort_key(t["target_group"], t["channel"]))
    return targets


def load_scratch_reference_lookup(results_root: Path) -> dict[tuple[str, str], dict[str, float]]:
    """Load existing in-domain 10-fold scratch results for Δ(Zero-Shot − Scratch) comparison."""
    lookup: dict[tuple[str, str], dict[str, float]] = {}

    # 1. WSC scratch results
    for wsc_csv in sorted(results_root.glob("wsc_*/ablation_summary_10fold.csv")):
        df = pd.read_csv(wsc_csv)
        for _, r in df.iterrows():
            ch = str(r["Channel"]).strip().upper()
            scope = "wsc_core" if str(r.get("Cohort_Scope", "core")).strip().lower() == "core" else "wsc_extended"
            lookup[(scope, ch)] = {
                "macro_f1": float(r["Pooled_Macro_F1"]),
                "kappa": float(r["Pooled_Kappa"]),
            }

    # 2. Dreem separated subgroup results (dod-h and dod-o rows!)
    for dreem_dir in sorted(results_root.glob("dreem_dod_*")):
        ab_path = dreem_dir / "ablation_summary_10fold.csv"
        sub_path = dreem_dir / "subgroup_summary_10fold.csv"
        if not ab_path.exists() or not sub_path.exists():
            continue
        ab_df = pd.read_csv(ab_path)
        cfg_to_ch = {str(r["Config"]): str(r["Channel"]).strip().upper() for _, r in ab_df.iterrows()}
        sub_df = pd.read_csv(sub_path)
        for _, r in sub_df.iterrows():
            subg = str(r["Subgroup"]).strip().lower()
            if subg not in {"dod-h", "dod-o"}:
                continue
            ch = cfg_to_ch.get(str(r["Config"]), "")
            if ch:
                lookup[(subg, ch)] = {
                    "macro_f1": float(r["Pooled_Macro_F1"]),
                    "kappa": float(r["Pooled_Kappa"]),
                    "acc": float(r["Pooled_ACC"]),
                }

    return lookup


def load_shhs1_fold_models(
    shhs1_results_dir: Path,
    source_names: list[str],
    base_model_config: dict[str, Any],
    device: torch.device,
) -> dict[str, list[TinySleepNet]]:
    """Load all 10 fold checkpoints (`fold00..fold09.pt`) for each requested SHHS1 source config."""
    loaded: dict[str, list[TinySleepNet]] = {}
    ckpt_root = shhs1_results_dir / "checkpoints"
    for src in source_names:
        src_dir = ckpt_root / src
        if not src_dir.exists():
            raise FileNotFoundError(
                f"SHHS1 checkpoint directory not found: {src_dir}. "
                f"Run on the GPU machine where SHHS1 checkpoints are stored or pass --shhs1-results-dir."
            )
        ckpt_files = sorted(src_dir.glob(f"{src}_fold*.pt"))
        if not ckpt_files:
            raise FileNotFoundError(f"No `{src}_fold*.pt` checkpoints found in {src_dir}.")

        models_for_src: list[TinySleepNet] = []
        for cp in ckpt_files:
            payload = torch.load(cp, map_location=device, weights_only=False)
            in_ch = int(payload.get("in_channels", 1))
            if in_ch != 1:
                raise ValueError(f"Source model '{src}' has in_channels={in_ch}; expected 1-channel model.")
            use_ctx = bool(payload.get("use_context", True))
            model = build_tinysleepnet_from_config(
                base_model_config, in_channels=1, use_context_override=use_ctx
            ).to(device)
            model.load_from_checkpoint_payload(payload)
            model.eval()
            models_for_src.append(model)
        loaded[src] = models_for_src
        print(f"[Loaded SHHS1 Source] {src}: {len(models_for_src)} fold checkpoints from {src_dir}")
    return loaded


@torch.no_grad()
def predict_single_channel_probs_multi_models(
    x_np: np.ndarray,
    models_by_source: dict[str, list[TinySleepNet]],
    device: torch.device,
    seq_len: int = 20,
    batch_size: int = 128,
) -> dict[str, np.ndarray]:
    """Run all fold checkpoints of each source model on one normalized `(N_epochs, 1, 3000)` recording.

    Returns `{source_name: probs_array}` of shape `(n_models, N_epochs, 5)` in float32.
    """
    n_epochs = x_np.shape[0]
    if n_epochs == 0:
        return {src: np.zeros((len(ms), 0, 5), dtype=np.float32) for src, ms in models_by_source.items()}

    is_cuda = device.type == "cuda"
    use_amp = is_cuda and hasattr(torch, "amp")
    amp_dtype = (
        torch.bfloat16
        if (is_cuda and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    # Pre-build GPU sequence tensors once for all 20 models!
    n_full = n_epochs // seq_len
    full_batches: list[torch.Tensor] = []
    if n_full > 0:
        win_np = x_np[: n_full * seq_len].reshape(n_full, seq_len, x_np.shape[1], x_np.shape[2])
        for ws in range(0, n_full, batch_size):
            we = min(ws + batch_size, n_full)
            full_batches.append(torch.from_numpy(win_np[ws:we]).to(device, dtype=torch.float32, non_blocking=is_cuda))

    rem = n_epochs - n_full * seq_len
    tail_tensor: torch.Tensor | None = None
    tail_take_last: int = 0
    if rem > 0:
        if n_epochs >= seq_len:
            tail_tensor = torch.from_numpy(x_np[n_epochs - seq_len : n_epochs]).unsqueeze(0).to(
                device, dtype=torch.float32, non_blocking=is_cuda
            )
            tail_take_last = rem
        else:
            tail_tensor = torch.from_numpy(x_np[n_full * seq_len : n_epochs]).unsqueeze(0).to(
                device, dtype=torch.float32, non_blocking=is_cuda
            )
            tail_take_last = rem

    out: dict[str, np.ndarray] = {}
    for src, model_list in models_by_source.items():
        n_m = len(model_list)
        src_probs = np.empty((n_m, n_epochs, 5), dtype=np.float32)
        for m_idx, model in enumerate(model_list):
            chunks: list[np.ndarray] = []
            if not model.use_context:
                for s in range(0, n_epochs, batch_size):
                    bx = torch.from_numpy(x_np[s : min(s + batch_size, n_epochs)]).to(device, dtype=torch.float32)
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            logits = model(bx)
                    else:
                        logits = model(bx)
                    chunks.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
            else:
                for bx in full_batches:
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            logits = model(bx)
                    else:
                        logits = model(bx)
                    chunks.append(F.softmax(logits.float(), dim=-1).reshape(-1, 5).cpu().numpy())
                if tail_tensor is not None:
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            t_logits = model(tail_tensor).squeeze(0)
                    else:
                        t_logits = model(tail_tensor).squeeze(0)
                    t_probs = F.softmax(t_logits.float(), dim=-1).cpu().numpy()
                    chunks.append(t_probs[-tail_take_last:])
            src_probs[m_idx] = np.concatenate(chunks, axis=0)
        out[src] = src_probs
    return out


def evaluate_zero_shot_dataset(
    dataset_name: str,
    processed_dir: Path,
    splits_path: Path,
    targets: list[dict[str, Any]],
    models_by_source: dict[str, list[TinySleepNet]],
    scratch_lookup: dict[tuple[str, str], dict[str, float]],
    device: torch.device,
    min_subjects: int = 20,
    seq_len: int = 20,
    epoch_sec: float = 30.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate all SHHS1 source models across all target channels of `dataset_name` in one I/O pass."""
    if not processed_dir.exists():
        print(f"[Skip {dataset_name}] Processed directory not found: {processed_dir}")
        return [], {}

    records = load_subject_records_from_dir(processed_dir, required_channels=None)
    if not records:
        print(f"[Skip {dataset_name}] Zero `.npz` recordings in {processed_dir}")
        return [], {}

    splits_data: list[dict[str, Any]] = []
    if splits_path.exists():
        splits_data = load_subject_cv_splits(splits_path)

    # Determine compatible subject IDs per target
    eligible_targets: list[dict[str, Any]] = []
    target_subj_sets: dict[str, set[str]] = {}
    for t in targets:
        pref = t["subject_prefix"]
        compat_ids = {
            str(r["subject_id"])
            for r in records
            if (not pref or str(r["subject_id"]).startswith(pref))
            and is_channel_config_compatible(r["channel_names"], t["channel_spec"])
        }
        if len(compat_ids) < min_subjects:
            print(f"  [Skip {t['target_config']}] Only {len(compat_ids)} compatible subjects (< {min_subjects}).")
            continue
        eligible_targets.append(t)
        target_subj_sets[t["target_config"]] = compat_ids

    if not eligible_targets:
        return [], {}

    # Accumulators: acc[t_cfg][src] -> list of (subject_id, y_true, probs_M_x_E_x_5)
    # Note: to keep RAM tiny (~150 MB even on 643 WSC subjects), store uint8 argmax preds per model
    # plus ensemble argmax pred & y_true per subject!
    subj_eval_store: dict[str, dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]] = {
        t["target_config"]: {src: {} for src in models_by_source} for t in eligible_targets
    }

    t0 = time.time()
    needed_subjects = set().union(*target_subj_sets.values())
    active_records = [r for r in records if str(r["subject_id"]) in needed_subjects]
    print(
        f"[Zero-Shot {dataset_name.upper()}] Evaluating {len(active_records)} subjects across "
        f"{len(eligible_targets)} target configs on {get_device_description(device)}..."
    )

    # Deduplicate identical physical channels on the same subject!
    for idx, rec in enumerate(active_records, start=1):
        sid = str(rec["subject_id"])
        y_true = np.asarray(rec["labels"], dtype=np.int64)
        matching_targets = [t for t in eligible_targets if sid in target_subj_sets[t["target_config"]]]
        if not matching_targets:
            continue

        ch_cache: dict[str, dict[str, np.ndarray]] = {}
        for t in matching_targets:
            ch_name = t["channel"]
            if ch_name not in ch_cache:
                x_np, _ = apply_channel_config(rec, t["channel_spec"], normalize=True)
                ch_cache[ch_name] = predict_single_channel_probs_multi_models(
                    x_np=x_np, models_by_source=models_by_source, device=device, seq_len=seq_len
                )
            probs_by_src = ch_cache[ch_name]
            for src, probs_m in probs_by_src.items():
                # probs_m: (M, E, 5)
                preds_per_model = probs_m.argmax(axis=-1).astype(np.int8)  # (M, E)
                ens_pred = probs_m.mean(axis=0).argmax(axis=-1).astype(np.int8)  # (E,)
                subj_eval_store[t["target_config"]][src][sid] = (
                    y_true.astype(np.int8),
                    preds_per_model,
                    ens_pred,
                )

        if idx % 50 == 0 or idx == len(active_records):
            print(f"  [{dataset_name.upper()}] Processed {idx}/{len(active_records)} subjects ({time.time() - t0:.1f}s)")

    summary_rows: list[dict[str, Any]] = []
    detail_bundle: dict[str, Any] = {}

    for t in eligible_targets:
        t_cfg = t["target_config"]
        t_grp = t["target_group"]
        ch_name = t["channel"]
        compat_sids = sorted(target_subj_sets[t_cfg])

        # Filter CV splits for fold-aligned 10% test evaluation (aligned with 80% WSC fine-tuning)
        filtered_folds = filter_splits_for_subjects(splits_data, set(compat_sids)) if splits_data else []

        scratch_ref = scratch_lookup.get((t_grp, ch_name.upper()))

        for src, model_list in models_by_source.items():
            n_models = len(model_list)
            store = subj_eval_store[t_cfg][src]

            # 1. Per-checkpoint full-cohort metrics (each SHHS1 model evaluated on ALL N target subjects)
            m_accs, m_kaps, m_mccs, m_mf1s, m_wf1s = [], [], [], [], []
            m_cms_norm: list[np.ndarray] = []

            y_true_all = np.concatenate([store[s][0].astype(np.int64) for s in compat_sids])
            for m_i in range(n_models):
                yp_i = np.concatenate([store[s][1][m_i].astype(np.int64) for s in compat_sids])
                cm_i = compute_confusion_matrix(y_true_all, yp_i, n_classes=5)
                ep_i = compute_all_epoch_metrics_from_cm(cm_i)
                m_accs.append(float(ep_i["accuracy"]))
                m_kaps.append(float(ep_i["kappa"]))
                m_mccs.append(float(ep_i["mcc"]))
                m_mf1s.append(float(ep_i["macro_f1"]))
                m_wf1s.append(float(ep_i["weighted_f1"]))
                m_cms_norm.append(normalize_confusion_matrix(cm_i))

            mean_cm_norm = np.mean(np.stack(m_cms_norm, axis=0), axis=0)
            std_cm_norm = np.std(np.stack(m_cms_norm, axis=0), axis=0)

            # 2. 10-Checkpoint Softmax Ensemble across all N subjects + Bland-Altman Clinical Agreement
            y_ens_all = np.concatenate([store[s][2].astype(np.int64) for s in compat_sids])
            ens_cm = compute_confusion_matrix(y_true_all, y_ens_all, n_classes=5)
            ens_ep = compute_all_epoch_metrics_from_cm(ens_cm)

            subj_hyp_records = [
                {
                    "subject_id": s,
                    "y_true": store[s][0].astype(np.int64),
                    "y_pred": store[s][2].astype(np.int64),
                }
                for s in compat_sids
            ]
            clin_agree = compute_bland_altman_agreement(subj_hyp_records, epoch_sec=epoch_sec)

            # 3. Fold-aligned 10% out-of-fold test evaluation (shhs1_fold_k -> target fold_k test split)
            fa_mf1_pooled = np.nan
            fa_kap_pooled = np.nan
            fa_mf1_mean = np.nan
            fa_mf1_std = np.nan
            if len(filtered_folds) == n_models:
                fa_true_pool, fa_pred_pool = [], []
                fa_fold_f1s = []
                for f_i, f_dict in enumerate(filtered_folds):
                    te_list = f_dict.get("test", f_dict.get("test_subjects", []))
                    te_ids = [s for s in te_list if s in store]
                    if not te_ids:
                        continue
                    yt_f = np.concatenate([store[s][0].astype(np.int64) for s in te_ids])
                    yp_f = np.concatenate([store[s][1][f_i].astype(np.int64) for s in te_ids])
                    fa_true_pool.append(yt_f)
                    fa_pred_pool.append(yp_f)
                    fa_fold_f1s.append(float(compute_all_epoch_metrics_from_cm(compute_confusion_matrix(yt_f, yp_f, 5))["macro_f1"]))
                if fa_true_pool:
                    fa_cm = compute_confusion_matrix(np.concatenate(fa_true_pool), np.concatenate(fa_pred_pool), 5)
                    fa_ep = compute_all_epoch_metrics_from_cm(fa_cm)
                    fa_mf1_pooled = float(fa_ep["macro_f1"])
                    fa_kap_pooled = float(fa_ep["kappa"])
                    fa_mf1_mean = float(np.mean(fa_fold_f1s))
                    fa_mf1_std = float(np.std(fa_fold_f1s))

            scratch_mf1 = float(scratch_ref["macro_f1"]) if scratch_ref else np.nan
            scratch_kap = float(scratch_ref["kappa"]) if scratch_ref else np.nan
            delta_mf1 = float(ens_ep["macro_f1"] - scratch_mf1) if not np.isnan(scratch_mf1) else np.nan

            row = {
                "Source_Model": src,
                "Source_Channel": "C4-A1" if "c4" in src else "C3-A2",
                "Target_Dataset": t["target_dataset"],
                "Target_Group": t_grp,
                "Target_Config": t_cfg,
                "Channel": ch_name,
                "Mastoid": t["mastoid"],
                "N_Subjects": len(compat_sids),
                "N_Epochs": int(ens_ep["n_epochs"]),
                "Model10_ACC_Mean": round(float(np.mean(m_accs)), 4),
                "Model10_ACC_SD": round(float(np.std(m_accs)), 4),
                "Model10_Kappa_Mean": round(float(np.mean(m_kaps)), 4),
                "Model10_Kappa_SD": round(float(np.std(m_kaps)), 4),
                "Model10_Macro_F1_Mean": round(float(np.mean(m_mf1s)), 4),
                "Model10_Macro_F1_SD": round(float(np.std(m_mf1s)), 4),
                "Ensemble_ACC": round(float(ens_ep["accuracy"]), 4),
                "Ensemble_Kappa": round(float(ens_ep["kappa"]), 4),
                "Ensemble_MCC": round(float(ens_ep["mcc"]), 4),
                "Ensemble_Macro_F1": round(float(ens_ep["macro_f1"]), 4),
                "FoldAligned_Macro_F1_Mean": round(fa_mf1_mean, 4) if not np.isnan(fa_mf1_mean) else np.nan,
                "FoldAligned_Macro_F1_SD": round(fa_mf1_std, 4) if not np.isnan(fa_mf1_std) else np.nan,
                "FoldAligned_Pooled_Macro_F1": round(fa_mf1_pooled, 4) if not np.isnan(fa_mf1_pooled) else np.nan,
                "FoldAligned_Pooled_Kappa": round(fa_kap_pooled, 4) if not np.isnan(fa_kap_pooled) else np.nan,
                "Scratch_Pooled_Macro_F1": round(scratch_mf1, 4) if not np.isnan(scratch_mf1) else np.nan,
                "Scratch_Pooled_Kappa": round(scratch_kap, 4) if not np.isnan(scratch_kap) else np.nan,
                "Delta_vs_Scratch_Macro_F1": round(delta_mf1, 4) if not np.isnan(delta_mf1) else np.nan,
                "F1_Wake": round(float(ens_ep["per_class"]["Wake"]["F1"]), 4),
                "F1_N1": round(float(ens_ep["per_class"]["N1"]["F1"]), 4),
                "F1_N2": round(float(ens_ep["per_class"]["N2"]["F1"]), 4),
                "F1_N3": round(float(ens_ep["per_class"]["N3"]["F1"]), 4),
                "F1_REM": round(float(ens_ep["per_class"]["REM"]["F1"]), 4),
                "TST_Bias_min": round(float(clin_agree["TST_min"]["bias_mean"]), 2),
                "TST_Pearson_r": round(float(clin_agree["TST_min"]["pearson_r"]), 3),
                "N3_Bias_min": round(float(clin_agree["N3_min"]["bias_mean"]), 2),
                "REM_Bias_min": round(float(clin_agree["REM_min"]["bias_mean"]), 2),
            }
            summary_rows.append(row)
            detail_bundle[f"{src}__{t_cfg}"] = {
                "source_model": src,
                "target_config": t_cfg,
                "target_group": t_grp,
                "channel": ch_name,
                "mastoid": t["mastoid"],
                "n_subjects": len(compat_sids),
                "n_epochs": int(ens_ep["n_epochs"]),
                "acc": float(np.mean(m_accs)),
                "kappa": float(np.mean(m_kaps)),
                "macro_f1": float(np.mean(m_mf1s)),
                "ensemble_metrics": ens_ep,
                "mean_cm_norm": mean_cm_norm.tolist(),
                "std_cm_norm": std_cm_norm.tolist(),
                "ensemble_cm": ens_cm.tolist(),
                "clinical_agreement": clin_agree,
            }

    return summary_rows, detail_bundle


def generate_all_transfer_figures(
    summary_df: pd.DataFrame,
    detail_bundle: dict[str, Any],
    out_dir: Path,
) -> list[Path]:
    """Generate all publication-grade figures (ordered by Cohort Group -> AASM Sensor Priority)."""
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    if summary_df.empty:
        return generated

    # 1. Master Zero-Shot vs Scratch Cleveland Forest Plot (Dreem separated + WSC)
    generated.append(
        plot_zeroshot_vs_scratch_forest(summary_df, fig_dir / "fig1_zeroshot_vs_scratch_forest.png")
    )

    # 2. Per-Stage F1 + Diverging Δ(Zero-Shot − Scratch) Heatmaps per Source Model
    for src in sorted(summary_df["Source_Model"].unique()):
        generated.append(
            plot_transfer_stage_and_delta_heatmap(
                summary_df, src, fig_dir / f"fig2_stage_f1_and_delta_heatmap_{src}.png"
            )
        )

    # 3. Separated Cohort Confusion Matrix Grids (DOD-H Healthy, DOD-O OSA, WSC) per Source Model
    for src in sorted(summary_df["Source_Model"].unique()):
        src_lbl = "SHHS1 1-Ch C4-A1" if "c4" in src else "SHHS1 1-Ch C3-A2"
        src_entries = [v for v in detail_bundle.values() if v["source_model"] == src]

        dodh_entries = [e for e in src_entries if e["target_group"] == "dod-h"]
        if dodh_entries:
            generated.append(
                plot_cohort_confusion_matrix_grid(
                    dodh_entries,
                    f"Zero-Shot {src_lbl} → Dreem DOD-H Healthy Cohort (All {len(dodh_entries)} Channels, N = 25)\n"
                    "10-Model Row-Normalized Confusion Matrices (Mean % ± SD %; AASM Priority Order)",
                    fig_dir / f"cm_1_dodh_healthy_{src}.png",
                    max_cols=4,
                )
            )

        dodo_entries = [e for e in src_entries if e["target_group"] == "dod-o"]
        if dodo_entries:
            generated.append(
                plot_cohort_confusion_matrix_grid(
                    dodo_entries,
                    f"Zero-Shot {src_lbl} → Dreem DOD-O Sleep Apnea Cohort (All {len(dodo_entries)} Channels, N = 55)\n"
                    "10-Model Row-Normalized Confusion Matrices (Mean % ± SD %; AASM Priority Order)",
                    fig_dir / f"cm_2_dodo_osa_{src}.png",
                    max_cols=4,
                )
            )

        wsc_entries = [e for e in src_entries if str(e["target_group"]).startswith("wsc")]
        if wsc_entries:
            generated.append(
                plot_cohort_confusion_matrix_grid(
                    wsc_entries,
                    f"Zero-Shot {src_lbl} → Wisconsin Sleep Cohort (All {len(wsc_entries)} Singular EEG Channels)\n"
                    "10-Model Row-Normalized Confusion Matrices (Mean % ± SD %; AASM Priority Order)",
                    fig_dir / f"cm_3_wsc_all_{src}.png",
                    max_cols=4,
                )
            )

    print(f"[Figures Ready] Generated {len(generated)} publication figures in {fig_dir}")
    return generated


def finetune_shhs1_on_wsc_80pct(
    shhs1_results_dir: Path,
    wsc_config_path: Path,
    source_model: str,
    wsc_targets: list[dict[str, Any]],
    out_dir: Path,
    ft_mode: str = "full",
    ft_lr: float = 2e-5,
    max_epochs: int = 40,
    patience: int = 12,
    max_folds: int | None = None,
) -> pd.DataFrame:
    """Fine-tune SHHS1 `source_model` fold-k checkpoints on WSC Fold-k 80% Train (10% Val, 10% Test)."""
    wsc_cfg = yaml.safe_load(wsc_config_path.read_text(encoding="utf-8"))
    device = resolve_device(str(wsc_cfg.get("training", {}).get("device", "auto")))
    is_dml = str(device).startswith("privateuseone")
    is_cuda = device.type == "cuda"
    use_amp = is_cuda and hasattr(torch, "amp")
    amp_dtype = (
        torch.bfloat16
        if (is_cuda and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    proc_dir = Path(wsc_cfg["paths"]["processed_dir"])
    if not proc_dir.is_absolute():
        proc_dir = PROJECT_ROOT / proc_dir
    splits_dir = Path(wsc_cfg["paths"]["splits_dir"])
    if not splits_dir.is_absolute():
        splits_dir = PROJECT_ROOT / splits_dir
    splits_path = splits_dir / wsc_cfg["paths"]["splits_filename"]
    records = load_subject_records_from_dir(proc_dir, required_channels=None)
    rec_by_id = {str(r["subject_id"]): r for r in records}
    all_folds = load_subject_cv_splits(splits_path)

    seq_len = int(wsc_cfg.get("model", {}).get("seq_len", 20))
    batch_size = int(wsc_cfg.get("training", {}).get("batch_size", 32))
    weight_decay = float(wsc_cfg.get("training", {}).get("weight_decay", 1e-3))
    cw_mode = wsc_cfg.get("training", {}).get("class_weighted_loss", "sqrt")
    aug_cfg = wsc_cfg.get("training", {}).get("augmentation", {})

    ckpt_src_dir = shhs1_results_dir / "checkpoints" / source_model
    summary_rows: list[dict[str, Any]] = []

    for t in wsc_targets:
        t_cfg = t["target_config"]
        ch_spec = t["channel_spec"]
        compat_ids = {sid for sid, r in rec_by_id.items() if is_channel_config_compatible(r["channel_names"], ch_spec)}
        if len(compat_ids) < 6:
            continue
        folds = filter_splits_for_subjects(all_folds, compat_ids)
        if max_folds is not None:
            folds = folds[:max_folds]

        fold_dir = out_dir / "folds" / f"{source_model}_to_{t_cfg}_{ft_mode}"
        ckpt_out_dir = out_dir / "checkpoints" / f"{source_model}_to_{t_cfg}_{ft_mode}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        ckpt_out_dir.mkdir(parents=True, exist_ok=True)

        fold_test_f1s, fold_test_kaps, fold_test_accs = [], [], []
        pooled_true, pooled_pred = [], []

        for f_idx, f_split in enumerate(folds):
            fold_json = fold_dir / f"fold_{f_idx:02d}.json"
            if fold_json.exists():
                cached = json.loads(fold_json.read_text(encoding="utf-8"))
                fold_test_f1s.append(float(cached["test_macro_f1"]))
                fold_test_kaps.append(float(cached["test_kappa"]))
                fold_test_accs.append(float(cached["test_acc"]))
                pooled_true.append(np.asarray(cached["y_true_pool"], dtype=np.int64))
                pooled_pred.append(np.asarray(cached["y_pred_pool"], dtype=np.int64))
                continue

            src_ckpt = ckpt_src_dir / f"{source_model}_fold{f_idx:02d}.pt"
            payload = torch.load(src_ckpt, map_location=device, weights_only=False)
            model = build_tinysleepnet_from_config(wsc_cfg, in_channels=1, use_context_override=True).to(device)
            model.load_from_checkpoint_payload(payload)
            configure_finetuning_mode(model, mode=ft_mode)

            tr_list = f_split.get("train", f_split.get("train_subjects", []))
            va_list = f_split.get("val", f_split.get("val_subjects", []))
            te_list = f_split.get("test", f_split.get("test_subjects", []))
            tr_recs = [rec_by_id[s] for s in tr_list if s in rec_by_id]
            va_recs = [rec_by_id[s] for s in va_list if s in rec_by_id]
            te_recs = [rec_by_id[s] for s in te_list if s in rec_by_id]

            train_ds = SleepStageDataset(
                subject_records=tr_recs,
                channel_config=ch_spec,
                use_context=True,
                seq_len=seq_len,
                is_train=True,
                augmentation_cfg=aug_cfg,
            )
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

            all_tr_labels = np.concatenate([r["labels"] for r in tr_recs])
            cw = compute_class_weights(all_tr_labels, n_classes=5, mode=cw_mode, device=device)
            criterion = nn.CrossEntropyLoss(weight=cw)

            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = (
                DirectMLAdam(trainable_params, lr=ft_lr, weight_decay=weight_decay)
                if is_dml
                else torch.optim.Adam(trainable_params, lr=ft_lr, weight_decay=weight_decay)
            )

            best_val_f1 = -1.0
            best_state = copy.deepcopy(model.state_dict())
            best_ep = 0
            no_improve = 0

            for ep in range(1, max_epochs + 1):
                train_ds.on_epoch_start()
                model.train()
                for bx, by in train_loader:
                    bx = bx.to(device, dtype=torch.float32, non_blocking=is_cuda)
                    by = by.to(device, dtype=torch.long, non_blocking=is_cuda)
                    optimizer.zero_grad(set_to_none=True)
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            logits = model(bx)
                            loss = criterion(logits.reshape(-1, 5), by.reshape(-1))
                    else:
                        logits = model(bx)
                        loss = criterion(logits.reshape(-1, 5), by.reshape(-1))
                    loss.backward()
                    _clip_grad_norm_dml_safe(trainable_params, max_norm=5.0, is_dml=is_dml)
                    optimizer.step()

                val_eval = evaluate_subject_list(model, va_recs, ch_spec, device=device, seq_len=seq_len)
                val_f1 = float(val_eval["epoch_metrics"]["macro_f1"])
                if val_f1 > best_val_f1 + 1e-5:
                    best_val_f1 = val_f1
                    best_state = copy.deepcopy(model.state_dict())
                    best_ep = ep
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break

            model.load_state_dict(best_state)
            torch.save(
                model.get_checkpoint_payload(
                    extra_metadata={
                        "source_model": source_model,
                        "target_config": t_cfg,
                        "ft_mode": ft_mode,
                        "fold": f_idx,
                        "best_epoch": best_ep,
                        "best_val_score": best_val_f1,
                    }
                ),
                ckpt_out_dir / f"{source_model}_to_{t_cfg}_{ft_mode}_fold{f_idx:02d}.pt",
            )

            te_eval = evaluate_subject_list(model, te_recs, ch_spec, device=device, seq_len=seq_len)
            te_ep = te_eval["epoch_metrics"]
            yt_p = np.concatenate([np.asarray(r["y_true"], dtype=np.int64) for r in te_eval["per_subject"]])
            yp_p = np.concatenate([np.asarray(r["y_pred"], dtype=np.int64) for r in te_eval["per_subject"]])

            fold_test_f1s.append(float(te_ep["macro_f1"]))
            fold_test_kaps.append(float(te_ep["kappa"]))
            fold_test_accs.append(float(te_ep["accuracy"]))
            pooled_true.append(yt_p)
            pooled_pred.append(yp_p)

            fold_json.write_text(
                json.dumps({
                    "fold": f_idx,
                    "best_epoch": best_ep,
                    "best_val_macro_f1": best_val_f1,
                    "test_acc": float(te_ep["accuracy"]),
                    "test_kappa": float(te_ep["kappa"]),
                    "test_macro_f1": float(te_ep["macro_f1"]),
                    "n_train_subjects": len(tr_recs),
                    "n_val_subjects": len(va_recs),
                    "n_test_subjects": len(te_recs),
                    "y_true_pool": yt_p.tolist(),
                    "y_pred_pool": yp_p.tolist(),
                }),
                encoding="utf-8",
            )
            print(
                f"  [FT 80% WSC | {source_model} -> {t_cfg} | Fold {f_idx:02d}] "
                f"best_ep={best_ep} | test_macro_f1={te_ep['macro_f1']:.3f} | test_kappa={te_ep['kappa']:.3f}"
            )

        cm_pool = compute_confusion_matrix(np.concatenate(pooled_true), np.concatenate(pooled_pred), 5)
        ep_pool = compute_all_epoch_metrics_from_cm(cm_pool)
        summary_rows.append({
            "Source_Model": source_model,
            "FT_Mode": ft_mode,
            "Target_Group": t["target_group"],
            "Target_Config": t_cfg,
            "Channel": t["channel"],
            "N_Subjects": len(compat_ids),
            "Finetuned_ACC_Mean": round(float(np.mean(fold_test_accs)), 4),
            "Finetuned_ACC_SD": round(float(np.std(fold_test_accs)), 4),
            "Finetuned_Kappa_Mean": round(float(np.mean(fold_test_kaps)), 4),
            "Finetuned_Kappa_SD": round(float(np.std(fold_test_kaps)), 4),
            "Finetuned_Macro_F1_Mean": round(float(np.mean(fold_test_f1s)), 4),
            "Finetuned_Macro_F1_SD": round(float(np.std(fold_test_f1s)), 4),
            "Pooled_Kappa": round(float(ep_pool["kappa"]), 4),
            "Pooled_Macro_F1": round(float(ep_pool["macro_f1"]), 4),
            "F1_Wake": round(float(ep_pool["per_class"]["Wake"]["F1"]), 4),
            "F1_N1": round(float(ep_pool["per_class"]["N1"]["F1"]), 4),
            "F1_N2": round(float(ep_pool["per_class"]["N2"]["F1"]), 4),
            "F1_N3": round(float(ep_pool["per_class"]["N3"]["F1"]), 4),
            "F1_REM": round(float(ep_pool["per_class"]["REM"]["F1"]), 4),
        })

    ft_df = sort_transfer_dataframe(pd.DataFrame(summary_rows))
    out_dir.mkdir(parents=True, exist_ok=True)
    ft_df.to_csv(out_dir / f"wsc_80pct_finetune_summary_{source_model}_{ft_mode}.csv", index=False)
    return ft_df


def run_dry_run_verification(persist_out_dir: str | Path | None = None) -> None:
    """Self-contained offline dry-run verifying SHHS1->(DOD-H, DOD-O, WSC) zero-shot + figure creation."""
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        shhs_dir = tmp_path / "shhs1_res"
        wsc_proc = tmp_path / "proc_wsc"
        dreem_proc = tmp_path / "proc_dreem"
        out_dir = Path(persist_out_dir) if persist_out_dir is not None else (tmp_path / "out_transfer")
        wsc_proc.mkdir(parents=True)
        dreem_proc.mkdir(parents=True)

        base_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "wsc_config.yaml").read_text(encoding="utf-8"))

        # Create 2 synthetic fold checkpoints for single_eeg_c4 and single_eeg_c3
        for src in ("single_eeg_c4", "single_eeg_c3"):
            cdir = shhs_dir / "checkpoints" / src
            cdir.mkdir(parents=True)
            for f_i in range(2):
                m = build_tinysleepnet_from_config(base_cfg, in_channels=1, use_context_override=True)
                torch.save(
                    m.get_checkpoint_payload(extra_metadata={"fold": f_i}),
                    cdir / f"{src}_fold{f_i:02d}.pt",
                )

        # Create synthetic preprocessed WSC (4 subjects) and Dreem (3 DOD-H + 3 DOD-O subjects)
        def write_npz(folder: Path, sid: str, ch_names: list[str], n_ep: int = 25) -> None:
            epochs = rng.normal(0.0, 1.0, size=(n_ep, len(ch_names), 3000)).astype(np.float32)
            labels = np.array([i % 5 for i in range(n_ep)], dtype=np.int64)
            save_preprocessed_subject(
                {
                    "subject_id": sid,
                    "epochs": epochs,
                    "labels": labels,
                    "valid_epoch_indices": np.arange(n_ep, dtype=np.int64),
                    "channel_names": ch_names,
                    "fs": 100,
                    "epoch_sec": 30.0,
                    "normalization": "zscore_per_recording",
                    "is_normalized": True,
                    "storage_dtype": "float16",
                },
                out_dir=folder,
            )

        wsc_sids = [f"wsc-90{i}-visit4" for i in range(4)]
        for s in wsc_sids:
            write_npz(wsc_proc, s, ["F3-M2", "C3-M2", "O2-M1", "O1-M2", "Fz-M2", "Cz-M2", "Pz-M2"])

        dodh_chs = list(DREEM_SHARED_EEG_CHANNELS) + list(DODH_ONLY_EEG_CHANNELS)
        dodo_chs = list(DREEM_SHARED_EEG_CHANNELS) + list(DODO_ONLY_EEG_CHANNELS)
        dodh_sids = [f"dodh_subj_{i}" for i in range(3)]
        dodo_sids = [f"dodo_subj_{i}" for i in range(3)]
        for s in dodh_sids:
            write_npz(dreem_proc, s, dodh_chs)
        for s in dodo_sids:
            write_npz(dreem_proc, s, dodo_chs)

        wsc_splits = tmp_path / "wsc_splits.json"
        wsc_splits.write_text(json.dumps({"splits": [
            {"fold": 0, "train": wsc_sids[:2], "val": [wsc_sids[2]], "test": [wsc_sids[3]]},
            {"fold": 1, "train": wsc_sids[2:], "val": [wsc_sids[0]], "test": [wsc_sids[1]]},
        ]}), encoding="utf-8")

        dreem_splits = tmp_path / "dreem_splits.json"
        dreem_splits.write_text(json.dumps({"splits": [
            {"fold": 0, "train": [dodh_sids[0], dodo_sids[0]], "val": [dodh_sids[1], dodo_sids[1]], "test": [dodh_sids[2], dodo_sids[2]]},
            {"fold": 1, "train": [dodh_sids[1], dodo_sids[1]], "val": [dodh_sids[2], dodo_sids[2]], "test": [dodh_sids[0], dodo_sids[0]]},
        ]}), encoding="utf-8")

        device = resolve_device("cpu")
        models = load_shhs1_fold_models(shhs_dir, ["single_eeg_c4", "single_eeg_c3"], base_cfg, device)
        scratch_lookup = load_scratch_reference_lookup(PROJECT_ROOT / "results")

        r_wsc, b_wsc = evaluate_zero_shot_dataset(
            "wsc", wsc_proc, wsc_splits,
            build_wsc_targets(PROJECT_ROOT / "configs" / "ablation_channels.yaml"),
            models, scratch_lookup, device, min_subjects=2,
        )
        r_drm, b_drm = evaluate_zero_shot_dataset(
            "dreem", dreem_proc, dreem_splits,
            build_separated_dreem_targets(),
            models, scratch_lookup, device, min_subjects=2,
        )
        df = sort_transfer_dataframe(pd.DataFrame(r_wsc + r_drm))
        bundle = {**b_wsc, **b_drm}
        figs = generate_all_transfer_figures(df, bundle, out_dir)
        print(f"[Dry-Run OK] Rows={len(df)} (2 sources x 27 targets), Figures={len(figs)} -> {out_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SHHS1 Single-Channel Cross-Dataset Evaluation & 80% WSC Fine-Tuning")
    p.add_argument("--stage", choices=["zero-shot", "finetune-wsc"], default="zero-shot",
                   help="Execution stage: 'zero-shot' (default) or 'finetune-wsc' (80%% WSC fine-tuning).")
    p.add_argument("--sources", default="single_eeg_c4,single_eeg_c3",
                   help="Comma-separated SHHS1 1-channel source configs (default: single_eeg_c4,single_eeg_c3).")
    p.add_argument("--shhs1-results-dir",
                   default="results/shhs1_healthy_n1738_ctxTrue_wsqrt_bs32_ep100_pat20",
                   help="Directory containing SHHS1 `checkpoints/<source>/<source>_foldXX.pt`.")
    p.add_argument("--wsc-config", default="configs/wsc_config.yaml")
    p.add_argument("--dreem-config", default="configs/dreem_config.yaml")
    p.add_argument("--ablation-config", default="configs/ablation_channels.yaml")
    p.add_argument("--wsc-channels", default="all",
                   help="WSC target scope for zero-shot or fine-tuning: 'all', 'core', 'extended', or config list.")
    p.add_argument("--out-dir", default="results/shhs1_transfer_zero_shot",
                   help="Output directory for zero-shot CSV, JSON, and publication figures.")
    p.add_argument("--ft-out-dir", default="results/shhs1_wsc80_finetuned",
                   help="Output directory when --stage finetune-wsc is run.")
    p.add_argument("--ft-mode", choices=["full", "head_only"], default="full",
                   help="Fine-tuning parameter mode ('full' CNN+LSTM at low lr, or 'head_only').")
    p.add_argument("--ft-lr", type=float, default=2e-5, help="Learning rate for 80%% WSC fine-tuning.")
    p.add_argument("--ft-epochs", type=int, default=40, help="Max epochs per fold for 80%% WSC fine-tuning.")
    p.add_argument("--ft-patience", type=int, default=12, help="Early-stopping patience on 10%% WSC val split.")
    p.add_argument("--plots-only", action="store_true",
                   help="Regenerate all figures from existing `zero_shot_summary.csv` and `zero_shot_metrics.json`.")
    p.add_argument("--dry-run", action="store_true",
                   help="Run fast offline synthetic verification of inference and figure generation.")
    p.add_argument("--dry-run-out-dir", default="",
                   help="Optional directory to persist dry-run figures for visual inspection.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run:
        run_dry_run_verification(persist_out_dir=args.dry_run_out_dir or None)
        return

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = out_dir / "zero_shot_summary.csv"
    metrics_json = out_dir / "zero_shot_metrics.json"

    if args.plots_only:
        if not summary_csv.exists() or not metrics_json.exists():
            raise FileNotFoundError(f"Cannot run --plots-only; missing {summary_csv} or {metrics_json}.")
        df = pd.read_csv(summary_csv)
        bundle = json.loads(metrics_json.read_text(encoding="utf-8"))
        generate_all_transfer_figures(df, bundle, out_dir)
        return

    source_names = [s.strip() for s in args.sources.split(",") if s.strip()]
    shhs1_dir = PROJECT_ROOT / args.shhs1_results_dir
    wsc_cfg = yaml.safe_load((PROJECT_ROOT / args.wsc_config).read_text(encoding="utf-8"))
    dreem_cfg = yaml.safe_load((PROJECT_ROOT / args.dreem_config).read_text(encoding="utf-8"))
    ablation_path = PROJECT_ROOT / args.ablation_config

    if args.stage == "finetune-wsc":
        ft_out = PROJECT_ROOT / args.ft_out_dir
        wsc_targets = build_wsc_targets(ablation_path, args.wsc_channels)
        all_ft = []
        for src in source_names:
            df_ft = finetune_shhs1_on_wsc_80pct(
                shhs1_results_dir=shhs1_dir,
                wsc_config_path=PROJECT_ROOT / args.wsc_config,
                source_model=src,
                wsc_targets=wsc_targets,
                out_dir=ft_out,
                ft_mode=args.ft_mode,
                ft_lr=args.ft_lr,
                max_epochs=args.ft_epochs,
                patience=args.ft_patience,
            )
            all_ft.append(df_ft)
        combined_ft = pd.concat(all_ft, ignore_index=True) if all_ft else pd.DataFrame()
        combined_ft.to_csv(ft_out / f"wsc_80pct_finetune_summary_all_{args.ft_mode}.csv", index=False)

        # If zero-shot summary exists, overlay fine-tuned WSC results onto the comparison forest plot!
        if summary_csv.exists() and not combined_ft.empty:
            zs_df = pd.read_csv(summary_csv)
            ft_primary = combined_ft[combined_ft["Source_Model"] == source_names[0]]
            ft_map_m = dict(zip(ft_primary["Target_Config"], ft_primary["Finetuned_Macro_F1_Mean"]))
            ft_map_s = dict(zip(ft_primary["Target_Config"], ft_primary["Finetuned_Macro_F1_SD"]))
            zs_df["Finetuned_Macro_F1_Mean"] = zs_df["Target_Config"].map(ft_map_m)
            zs_df["Finetuned_Macro_F1_SD"] = zs_df["Target_Config"].map(ft_map_s)
            plot_zeroshot_vs_scratch_forest(
                zs_df, ft_out / "figures" / f"fig_wsc80_finetuned_vs_zeroshot_vs_scratch_{args.ft_mode}.png"
            )
        print(f"\n[80% WSC Fine-Tuning Complete] Results saved in {ft_out}")
        return

    # Default Stage: Zero-Shot Evaluation across WSC + Cohort-Separated Dreem (DOD-H & DOD-O)
    device = resolve_device(str(wsc_cfg.get("training", {}).get("device", "auto")))
    models_by_source = load_shhs1_fold_models(shhs1_dir, source_names, wsc_cfg, device)
    scratch_lookup = load_scratch_reference_lookup(PROJECT_ROOT / "results")

    wsc_rows, wsc_bundle = evaluate_zero_shot_dataset(
        dataset_name="wsc",
        processed_dir=PROJECT_ROOT / wsc_cfg["paths"]["processed_dir"],
        splits_path=PROJECT_ROOT / wsc_cfg["paths"]["splits_dir"] / wsc_cfg["paths"]["splits_filename"],
        targets=build_wsc_targets(ablation_path, args.wsc_channels),
        models_by_source=models_by_source,
        scratch_lookup=scratch_lookup,
        device=device,
        min_subjects=int(wsc_cfg.get("cohort_filter", {}).get("min_subjects_per_config", 20)),
        seq_len=int(wsc_cfg.get("model", {}).get("seq_len", 20)),
    )

    dreem_rows, dreem_bundle = evaluate_zero_shot_dataset(
        dataset_name="dreem",
        processed_dir=PROJECT_ROOT / dreem_cfg["paths"]["processed_dir"],
        splits_path=PROJECT_ROOT / dreem_cfg["paths"]["splits_dir"] / dreem_cfg["paths"]["splits_filename"],
        targets=build_separated_dreem_targets(),
        models_by_source=models_by_source,
        scratch_lookup=scratch_lookup,
        device=device,
        min_subjects=5,
        seq_len=int(dreem_cfg.get("model", {}).get("seq_len", 20)),
    )

    all_rows = wsc_rows + dreem_rows
    all_bundle = {**wsc_bundle, **dreem_bundle}
    if not all_rows:
        raise RuntimeError(
            "No preprocessed WSC or Dreem recordings were found. "
            "Run on spark-sleeplab where data/processed/wsc and data/processed/dreem_dod exist."
        )

    summary_df = sort_transfer_dataframe(pd.DataFrame(all_rows))
    summary_df.to_csv(summary_csv, index=False)
    metrics_json.write_text(json.dumps(all_bundle, indent=2), encoding="utf-8")

    generate_all_transfer_figures(summary_df, all_bundle, out_dir)

    print(f"\n=== Zero-Shot Cross-Dataset Summary ({len(summary_df)} evaluations) ===")
    disp_cols = [
        "Source_Channel", "Target_Group", "Channel", "N_Subjects",
        "Model10_Macro_F1_Mean", "Model10_Macro_F1_SD", "Ensemble_Macro_F1",
        "Scratch_Pooled_Macro_F1", "Delta_vs_Scratch_Macro_F1",
    ]
    print(summary_df[disp_cols].to_string(index=False))
    print(f"\nSaved summary CSV -> {summary_csv}")
    print(f"Saved metrics JSON -> {metrics_json}")
    print(f"Saved figures -> {out_dir / 'figures'}")


if __name__ == "__main__":
    main()
