"""Wisconsin Sleep Cohort (WSC) NSRR Downloader, Harmonized EDF/Annot Preprocessor, and CV Splits.

Supports healthy-cohort selection from `wsc-harmonized-dataset-0.10.0.csv`, streaming
download from `sleepdata.org/datasets/wsc/files/a/{token}/m/nsrr-py/harmonized/...`,
harmonized `.annot` stage parsing (both 30s-per-row and run-length spans), standardized
100 Hz bandpass + 60 Hz notch preprocessing across all EEG channels in each EDF,
`.npz` caching, and visit-stratified subject-independent 10-fold CV splits.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import pandas as pd
import pyedflib

from src.data.dataset import load_subject_cv_splits
from src.data.preprocessing import (
    _EDFLIB_LOCK,
    _download_url_to_file,
    preprocess_channel,
    resolve_nsrr_token,
    save_preprocessed_subject,
)

WSC_CORE_EEG_CHANNELS: tuple[str, ...] = (
    "C3-M2",
    "F3-M2",
    "O1-M2",
    "O2-M1",
)
WSC_EXTENDED_EEG_CHANNELS: tuple[str, ...] = (
    "Fz-M2",
    "Cz-M2",
    "Pz-M2",
    "F4-M2",
    "F3-LM",
    "C3-LM",
    "O1-LM",
)
WSC_ALL_CONFIGURED_EEG_CHANNELS: tuple[str, ...] = (
    *WSC_CORE_EEG_CHANNELS,
    *WSC_EXTENDED_EEG_CHANNELS,
)

_NON_EEG_LABELS: frozenset[str] = frozenset({
    "LOC",
    "ROC",
    "E1",
    "E2",
    "EMG",
    "LEG",
    "SNORE",
    "ECG",
    "EKG",
    "THERMISTOR",
    "THERMISTOR_ORAL",
    "NASAL_PRES",
    "AIRFLOW",
    "FLOW",
    "NASALFLOW",
    "ORALFLOW",
    "THORAX",
    "ABDOMEN",
    "SUM",
    "SPO2",
    "POSITION",
    "CHIN",
    "CCHIN_L",
    "CCHIN_R",
    "LLEG_R",
    "RLEG_R",
    "PULSE",
    "PLETH",
    "HR",
    "PAP",
    "EDF ANNOTATIONS",
})

_CANONICAL_WSC_EEG_MAP: dict[str, str] = {
    ch.upper().replace("_", "-"): ch for ch in WSC_ALL_CONFIGURED_EEG_CHANNELS
}
_CANONICAL_WSC_EEG_MAP.update({
    "C4-M1": "C4-M1",
    "F4-M1": "F4-M1",
    "F4-AVG": "F4-AVG",
    "FZ-AVG": "Fz-AVG",
    "CZ-AVG": "Cz-AVG",
    "C3-AVG": "C3-AVG",
    "PZ-AVG": "Pz-AVG",
    "O1-AVG": "O1-AVG",
    "FZ-LM": "Fz-LM",
    "CZ-LM": "Cz-LM",
    "PZ-LM": "Pz-LM",
})

_WSC_STAGE_TOKEN_MAP: dict[str, int] = {
    "W": 0,
    "WAKE": 0,
    "N1": 1,
    "S1": 1,
    "STAGE 1": 1,
    "1": 1,
    "N2": 2,
    "S2": 2,
    "STAGE 2": 2,
    "2": 2,
    "N3": 3,
    "N4": 3,
    "S3": 3,
    "S4": 3,
    "STAGE 3": 3,
    "STAGE 4": 3,
    "3": 3,
    "4": 3,
    "R": 4,
    "REM": 4,
    "?": -1,
    "U": -1,
    "L": -1,
    "M": -1,
    "NS": -1,
    "UNSCORED": -1,
    "UNKNOWN": -1,
    "MOVEMENT": -1,
}

_SUBJECT_ID_RE = re.compile(r"^wsc-(\d+)-visit(\d+)$")


def _normalize_wsc_eeg_label(raw_label: str) -> str | None:
    cleaned = str(raw_label).strip()
    if not cleaned:
        return None
    upper_orig = cleaned.upper()
    if upper_orig in _NON_EEG_LABELS:
        return None
    upper_hyphen = upper_orig.replace("_", "-")
    if upper_hyphen in _NON_EEG_LABELS:
        return None
    if upper_hyphen in _CANONICAL_WSC_EEG_MAP:
        return _CANONICAL_WSC_EEG_MAP[upper_hyphen]
    # Preserve standard 10-20 midline lowercase 'z' when seen in unfamiliar derivations
    return re.sub(r"([FCPT])Z\b", lambda m: f"{m.group(1)}z", upper_hyphen)


def _nsrr_wsc_url(nsrr_token: str, remote_rel_path: str) -> str:
    rel = remote_rel_path.lstrip("/")
    return f"https://sleepdata.org/datasets/wsc/files/a/{nsrr_token}/m/nsrr-py/{rel}"


def _redact_token(msg: str, token: str | None) -> str:
    if token and token in msg:
        return msg.replace(token, "<NSRR_TOKEN>")
    return msg


def ensure_wsc_metadata_csv(
    config: dict[str, Any],
    nsrr_token: str | None = None,
    root_dir: str | Path = ".",
) -> Path:
    """Return local WSC harmonized CSV path, downloading it from NSRR if missing."""
    root = Path(root_dir)
    csv_rel = config.get("paths", {}).get(
        "metadata_csv", "Dataset_Information/wsc-harmonized-dataset-0.10.0.csv"
    )
    csv_path = Path(csv_rel) if Path(csv_rel).is_absolute() else root / csv_rel
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return csv_path

    token = resolve_nsrr_token(nsrr_token=nsrr_token, root_dir=root)
    if not token:
        raise FileNotFoundError(
            f"WSC metadata CSV '{csv_path}' not found and no NSRR token is available. "
            "Provide --nsrr-token, set NSRR_TOKEN, or save the token in .nsrr_token."
        )

    remote_path = config.get("dataset", {}).get(
        "metadata_remote_path", "datasets/wsc-harmonized-dataset-0.10.0.csv"
    )
    url = _nsrr_wsc_url(token, str(remote_path))
    try:
        _download_url_to_file(url, csv_path)
    except Exception as exc:
        raise RuntimeError(_redact_token(str(exc), token)) from None
    return csv_path


def select_wsc_cohort(
    metadata_csv: str | Path,
    config: dict[str, Any],
    save_csv_path: str | Path | None = None,
) -> tuple[list[str], pd.DataFrame]:
    """Filter WSC harmonized cohort metadata to target subjects/visits.

    Applies:
      - Valid PSG visits (`wsc_vst >= 1` and non-null `nsrr_file_prefix`)
      - Healthy-only AHI cutoff (`nsrr_ahi_hp4u_aasm15 < max_ahi`, default `< 5.0`)
      - One visit per unique `nsrrid` (latest visit by default to maximize frontal `F3-M2`/`Fz-M2` coverage)
    """
    df = pd.read_csv(metadata_csv, low_memory=False)
    df["nsrrid"] = pd.to_numeric(df["nsrrid"], errors="coerce")
    df["wsc_vst"] = pd.to_numeric(df["wsc_vst"], errors="coerce")
    df = df[df["nsrrid"].notna() & (df["wsc_vst"] >= 1) & df["nsrr_file_prefix"].notna()].copy()
    df["nsrrid_int"] = df["nsrrid"].astype(int)
    df["visit_int"] = df["wsc_vst"].astype(int)

    cf = config.get("cohort_filter", {})
    if bool(cf.get("enabled", True)) and bool(cf.get("healthy_only", True)):
        ahi_col = str(cf.get("ahi_column", "nsrr_ahi_hp4u_aasm15"))
        max_ahi = float(cf.get("max_ahi", 5.0))
        if ahi_col not in df.columns:
            raise KeyError(f"AHI column '{ahi_col}' not found in {metadata_csv}")
        df[ahi_col] = pd.to_numeric(df[ahi_col], errors="coerce")
        df = df[df[ahi_col].notna() & (df[ahi_col] < max_ahi)].copy()

    min_hours = float(cf.get("min_recording_hours", 0.0) or 0.0)
    if min_hours > 0.0 and "nsrr_tst_f1" in df.columns:
        df["nsrr_tst_f1"] = pd.to_numeric(df["nsrr_tst_f1"], errors="coerce")
        df = df[df["nsrr_tst_f1"].fillna(0.0) >= (min_hours * 60.0)].copy()

    df = df.sort_values(["nsrrid_int", "visit_int"], kind="mergesort")
    if bool(cf.get("one_visit_per_subject", True)):
        sel_mode = str(cf.get("visit_selection", "latest")).strip().lower()
        keep_arg = "last" if sel_mode == "latest" else "first"
        df = df.drop_duplicates(subset=["nsrrid_int"], keep=keep_arg).copy()

    df["subject_id"] = [
        f"wsc-{nid}-visit{vst}" for nid, vst in zip(df["nsrrid_int"], df["visit_int"])
    ]
    df = df.sort_values("subject_id", kind="mergesort").reset_index(drop=True)

    max_subjects = cf.get("max_subjects", None)
    if max_subjects is not None:
        df = df.head(int(max_subjects)).copy()

    if save_csv_path is not None:
        out_csv = Path(save_csv_path)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        cols = [
            c
            for c in (
                "subject_id",
                "nsrrid",
                "wsc_vst",
                "nsrr_age",
                "nsrr_sex",
                "nsrr_bmi",
                "nsrr_ahi_hp4u_aasm15",
                "nsrr_ahi_hp3u",
                "nsrr_tst_f1",
                "nsrr_ttleffsp_f1",
                "nsrr_file_prefix",
            )
            if c in df.columns
        ]
        df[cols].to_csv(out_csv, index=False)

    return df["subject_id"].tolist(), df


def parse_wsc_harmonized_annot(
    annot_path: str | Path,
    n_epochs_hint: int | None = None,
    epoch_sec: float = 30.0,
) -> np.ndarray:
    """Parse an NSRR WSC harmonized `.annot` TSV into per-epoch integer labels (`0..4`, `-1` unscored).

    Handles both 30s-per-row files and run-length multi-epoch spans while ignoring non-stage events.
    """
    spans: list[tuple[int, int, int]] = []
    max_end_ep = int(n_epochs_hint or 0)

    with open(annot_path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 5:
                continue
            cls_tok = parts[0].strip().upper()
            if cls_tok == "CLASS" or cls_tok not in _WSC_STAGE_TOKEN_MAP:
                continue
            try:
                start_sec = float(parts[3])
                stop_sec = float(parts[4])
            except ValueError:
                continue
            if stop_sec <= start_sec:
                continue
            ep_start = max(0, int(round(start_sec / epoch_sec)))
            ep_end = max(ep_start + 1, int(round(stop_sec / epoch_sec)))
            stage_id = _WSC_STAGE_TOKEN_MAP[cls_tok]
            spans.append((ep_start, ep_end, stage_id))
            if ep_end > max_end_ep:
                max_end_ep = ep_end

    labels = np.full(max_end_ep, -1, dtype=np.int64)
    for ep_start, ep_end, stage_id in spans:
        labels[ep_start:ep_end] = stage_id
    return labels


def _unit_scale_to_uv(phys_dim: str | None) -> float:
    if not phys_dim:
        return 1.0
    u = str(phys_dim).strip().lower()
    if u in {"v", "volt", "volts"}:
        return 1e6
    if u in {"mv", "millivolt", "millivolts"}:
        return 1e3
    return 1.0


def read_wsc_edf_eeg_channels(
    edf_path: str | Path,
) -> tuple[dict[str, np.ndarray], dict[str, float], float]:
    """Read all normalized EEG derivations and their sampling rates from a WSC harmonized EDF."""
    edf_p = Path(edf_path)
    with _EDFLIB_LOCK:
        reader = pyedflib.EdfReader(str(edf_p))
        try:
            raw_labels = reader.getSignalLabels()
            duration_sec = float(reader.getFileDuration())
            signals: dict[str, np.ndarray] = {}
            fs_map: dict[str, float] = {}
            for idx, raw_lbl in enumerate(raw_labels):
                canon = _normalize_wsc_eeg_label(raw_lbl)
                if canon is None or canon in signals:
                    continue
                scale = _unit_scale_to_uv(reader.getPhysicalDimension(idx))
                arr = reader.readSignal(idx).astype(np.float64) * scale
                if not np.all(np.isfinite(arr)):
                    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                signals[canon] = arr
                fs_map[canon] = float(reader.getSampleFrequency(idx))
        finally:
            reader.close()
    return signals, fs_map, duration_sec


def preprocess_wsc_subject(
    edf_path: str | Path,
    annot_path: str | Path,
    subject_id: str,
    config: dict[str, Any],
) -> dict[str, Any] | None:
    """Filter, resample (100 Hz), epoch (30s), and filter stages for one WSC harmonized night.

    Stores epochs in physical uV (`is_normalized=False`) matching SHHS1 so downstream
    `channel_sim.apply_channel_config` performs per-recording z-score normalization uniformly.
    """
    prep = config.get("preprocessing", {})
    target_fs = float(prep.get("target_fs", 100.0))
    epoch_sec = float(prep.get("epoch_sec", 30.0))
    bp = prep.get("bandpass", {})
    low_hz = float(bp.get("low_hz", 0.2))
    high_hz = float(bp.get("high_hz", 49.0))
    order = int(bp.get("order", 5))
    zero_phase = bool(bp.get("zero_phase", True))

    notch_cfg = prep.get("notch", {})
    notch_enabled = bool(notch_cfg.get("enabled", True))
    notch_freq: float | None = None
    if notch_enabled:
        notch_freq = float(
            notch_cfg.get("freq_hz")
            or config.get("dataset", {}).get("mains_freq_hz")
            or 60.0
        )
    notch_q = float(notch_cfg.get("q", 30.0))
    norm_mode = str(prep.get("normalization", "zscore_per_recording"))
    storage_dtype = str(prep.get("storage_dtype", "float16"))

    signals, fs_map, duration_sec = read_wsc_edf_eeg_channels(edf_path)
    if not signals:
        return None

    ordered_channels = list(signals.keys())
    samples_per_epoch = int(round(target_fs * epoch_sec))

    processed_traces: list[np.ndarray] = []
    for ch in ordered_channels:
        sig_out = preprocess_channel(
            raw_signal=signals[ch],
            orig_fs=fs_map[ch],
            target_fs=target_fs,
            low_hz=low_hz,
            high_hz=high_hz,
            order=order,
            zero_phase=zero_phase,
            notch_freq=notch_freq,
            notch_q=notch_q,
        )
        processed_traces.append(sig_out)

    n_sig_epochs = min(len(tr) // samples_per_epoch for tr in processed_traces)
    n_epochs_hint = max(n_sig_epochs, int(duration_sec // epoch_sec))
    hypnogram = parse_wsc_harmonized_annot(
        annot_path=annot_path,
        n_epochs_hint=n_epochs_hint,
        epoch_sec=epoch_sec,
    )

    n_common_epochs = min(n_sig_epochs, len(hypnogram))
    if n_common_epochs <= 0:
        return None

    n_samples = n_common_epochs * samples_per_epoch
    stacked = np.stack(
        [
            tr[:n_samples].reshape(n_common_epochs, samples_per_epoch)
            for tr in processed_traces
        ],
        axis=1,
    ).astype(np.float32, copy=False)

    labels_all = hypnogram[:n_common_epochs]
    valid_mask = (labels_all >= 0) & (labels_all <= 4)
    n_valid = int(np.sum(valid_mask))
    if n_valid == 0:
        return None

    epochs_valid = np.clip(stacked[valid_mask], -60000.0, 60000.0).astype(np.float32, copy=False)
    labels_valid = labels_all[valid_mask].astype(np.int64)
    valid_epoch_indices = np.where(valid_mask)[0].astype(np.int64)

    return {
        "subject_id": str(subject_id),
        "epochs": epochs_valid,
        "labels": labels_valid,
        "valid_epoch_indices": valid_epoch_indices,
        "channel_names": ordered_channels,
        "fs": int(round(target_fs)),
        "epoch_sec": float(epoch_sec),
        "normalization": norm_mode,
        "is_normalized": False,
        "storage_dtype": storage_dtype,
    }


def download_wsc_subject_from_nsrr(
    subject_id: str,
    edf_dir: str | Path,
    annotation_dir: str | Path,
    nsrr_token: str,
    source_subdir: str = "harmonized",
) -> tuple[Path, Path]:
    """Download `{subject_id}.edf` and `{subject_id}.annot` from NSRR (`wsc/harmonized`)."""
    edf_out_dir = Path(edf_dir)
    ann_out_dir = Path(annotation_dir)
    edf_path = edf_out_dir / f"{subject_id}.edf"
    annot_path = ann_out_dir / f"{subject_id}.annot"

    annot_url = _nsrr_wsc_url(nsrr_token, f"{source_subdir}/{subject_id}.annot")
    edf_url = _nsrr_wsc_url(nsrr_token, f"{source_subdir}/{subject_id}.edf")

    try:
        if not annot_path.exists() or annot_path.stat().st_size == 0:
            _download_url_to_file(annot_url, annot_path)
            time.sleep(0.3)
        if not edf_path.exists() or edf_path.stat().st_size == 0:
            _download_url_to_file(edf_url, edf_path)
    except Exception as exc:
        raise RuntimeError(_redact_token(str(exc), nsrr_token)) from None

    return edf_path, annot_path


def _process_one_wsc_subject(
    sid: str,
    edf_dir: Path,
    annot_dir: Path,
    processed_dir: Path,
    config: dict[str, Any],
    nsrr_token: str | None,
    overwrite: bool,
    delete_raw_edf: bool,
    source_subdir: str,
) -> tuple[str, Path | None, list[str], str]:
    out_path = processed_dir / f"{sid}.npz"
    if out_path.exists() and not overwrite:
        return sid, out_path, [], "cached"

    edf_path = edf_dir / f"{sid}.edf"
    annot_path = annot_dir / f"{sid}.annot"
    if not edf_path.exists() or not annot_path.exists():
        if not nsrr_token:
            raise FileNotFoundError(
                f"Missing raw WSC files for '{sid}' ({edf_path} / {annot_path}) and no NSRR token provided."
            )
        edf_path, annot_path = download_wsc_subject_from_nsrr(
            subject_id=sid,
            edf_dir=edf_dir,
            annotation_dir=annot_dir,
            nsrr_token=nsrr_token,
            source_subdir=source_subdir,
        )

    subj_dict = preprocess_wsc_subject(
        edf_path=edf_path,
        annot_path=annot_path,
        subject_id=sid,
        config=config,
    )
    if subj_dict is None:
        return sid, None, [], "skipped_unscored"

    prep = config.get("preprocessing", {})
    saved = save_preprocessed_subject(
        subj_dict,
        out_dir=processed_dir,
        storage_dtype=str(prep.get("storage_dtype", "float16")),
        compressed=bool(prep.get("compressed", False)),
    )
    if delete_raw_edf and edf_path.exists():
        try:
            edf_path.unlink()
        except OSError:
            pass
    return sid, saved, list(subj_dict["channel_names"]), "processed"


def preprocess_all_wsc_recordings(
    config: dict[str, Any],
    subject_ids: list[str] | None = None,
    nsrr_token: str | None = None,
    overwrite: bool = False,
    limit: int | None = None,
    workers: int | None = None,
    root_dir: str | Path = ".",
    verbose: bool = True,
) -> list[Path]:
    """Download (if missing), preprocess, and cache WSC harmonized EDF+.annot recordings as `.npz`."""
    root = Path(root_dir)
    paths = config.get("paths", {})
    edf_dir = Path(paths.get("edf_dir", "data/raw/wsc/harmonized"))
    if not edf_dir.is_absolute():
        edf_dir = root / edf_dir
    annot_dir = Path(paths.get("annotation_dir", "data/raw/wsc/harmonized"))
    if not annot_dir.is_absolute():
        annot_dir = root / annot_dir
    processed_dir = Path(paths.get("processed_dir", "data/processed/wsc"))
    if not processed_dir.is_absolute():
        processed_dir = root / processed_dir
    processed_dir.mkdir(parents=True, exist_ok=True)

    token = resolve_nsrr_token(nsrr_token=nsrr_token, root_dir=root)
    prep = config.get("preprocessing", {})
    delete_raw_edf = bool(prep.get("delete_raw_edf_after_preprocess", True))
    max_workers = int(workers if workers is not None else prep.get("download_workers", 4))
    source_subdir = str(config.get("dataset", {}).get("source_subdir", "harmonized"))

    if subject_ids is None:
        csv_path = ensure_wsc_metadata_csv(config=config, nsrr_token=token, root_dir=root)
        splits_dir = Path(paths.get("splits_dir", "data/splits"))
        if not splits_dir.is_absolute():
            splits_dir = root / splits_dir
        manifest_path = splits_dir / str(
            paths.get("cohort_manifest_filename", "wsc_selected_cohort.csv")
        )
        subject_ids, _ = select_wsc_cohort(
            metadata_csv=csv_path,
            config=config,
            save_csv_path=manifest_path,
        )

    target_ids = list(subject_ids[: int(limit)]) if limit is not None else list(subject_ids)
    pending_ids: list[str] = []
    saved_paths: list[Path] = []
    n_cached = 0

    for sid in target_ids:
        out_p = processed_dir / f"{sid}.npz"
        if out_p.exists() and not overwrite:
            saved_paths.append(out_p)
            n_cached += 1
        else:
            pending_ids.append(sid)

    if verbose:
        print(
            f"  [WSC Prep] total_cohort={len(target_ids)}, already_cached={n_cached}, "
            f"to_process={len(pending_ids)}, workers={max_workers}",
            flush=True,
        )

    n_processed = 0
    n_skipped_unscored = 0
    channel_counts: dict[str, int] = {}

    if pending_ids:
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futures = {
                pool.submit(
                    _process_one_wsc_subject,
                    sid,
                    edf_dir,
                    annot_dir,
                    processed_dir,
                    config,
                    token,
                    overwrite,
                    delete_raw_edf,
                    source_subdir,
                ): sid
                for sid in pending_ids
            }
            for idx, fut in enumerate(as_completed(futures), start=1):
                sid, saved_p, chs, status = fut.result()
                if status == "processed" and saved_p is not None:
                    saved_paths.append(saved_p)
                    n_processed += 1
                    for ch in chs:
                        channel_counts[ch] = channel_counts.get(ch, 0) + 1
                    if verbose and (n_processed <= 5 or idx % 25 == 0 or idx == len(pending_ids)):
                        print(
                            f"  [WSC Prep {idx}/{len(pending_ids)}] Saved {sid}.npz (channels={chs})",
                            flush=True,
                        )
                elif status == "skipped_unscored":
                    n_skipped_unscored += 1

    if verbose:
        print(
            f"  [WSC Prep Summary] ready={len(saved_paths)} "
            f"(newly_processed={n_processed}, cached={n_cached}, skipped_unscored={n_skipped_unscored})"
        )
        if channel_counts:
            print(f"  [WSC New Channels Histogram] {dict(sorted(channel_counts.items()))}")

    return sorted(saved_paths)


def _parse_nsrrid_and_visit(subject_id: str) -> tuple[str, str]:
    m = _SUBJECT_ID_RE.match(str(subject_id))
    if m:
        return m.group(1), f"visit{m.group(2)}"
    return str(subject_id), "visit0"


def generate_wsc_cv_splits(
    subject_ids: list[str],
    n_folds: int = 10,
    seed: int = 42,
    save_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Generate visit-stratified, strictly subject-grouped (`nsrrid`-grouped) K-fold CV splits."""
    unique_ids = sorted(list(dict.fromkeys(str(s) for s in subject_ids)))
    groups_by_person: dict[str, list[str]] = {}
    visit_by_person: dict[str, str] = {}

    for sid in unique_ids:
        person_id, visit_tag = _parse_nsrrid_and_visit(sid)
        groups_by_person.setdefault(person_id, []).append(sid)
        visit_by_person[person_id] = max(visit_by_person.get(person_id, "visit0"), visit_tag)

    n_persons = len(groups_by_person)
    if n_persons < 3:
        raise ValueError(f"At least 3 unique subjects are required for CV splits, got {n_persons}.")
    effective_folds = min(n_folds, n_persons)

    rng = np.random.default_rng(seed)
    by_visit: dict[str, list[str]] = {}
    for person_id in sorted(groups_by_person.keys()):
        by_visit.setdefault(visit_by_person[person_id], []).append(person_id)

    ordered_persons: list[str] = []
    for visit_tag in sorted(by_visit.keys()):
        permuted = [str(p) for p in rng.permutation(by_visit[visit_tag])]
        ordered_persons.extend(permuted)

    buckets: list[list[str]] = [[] for _ in range(effective_folds)]
    for i, person_id in enumerate(ordered_persons):
        buckets[i % effective_folds].extend(groups_by_person[person_id])

    splits: list[dict[str, Any]] = []
    for fold_idx in range(effective_folds):
        test_ids = sorted(buckets[fold_idx])
        val_ids = sorted(buckets[(fold_idx + 1) % effective_folds])
        train_ids = sorted(
            [
                s
                for b_idx, bucket in enumerate(buckets)
                if b_idx not in (fold_idx, (fold_idx + 1) % effective_folds)
                for s in bucket
            ]
        )
        assert set(train_ids).isdisjoint(val_ids)
        assert set(train_ids).isdisjoint(test_ids)
        assert set(val_ids).isdisjoint(test_ids)
        splits.append(
            {
                "fold": fold_idx,
                "train": train_ids,
                "val": val_ids,
                "test": test_ids,
            }
        )

    if save_path is not None:
        save_p = Path(save_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        with open(save_p, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "seed": seed,
                    "n_folds": effective_folds,
                    "n_subjects": len(unique_ids),
                    "n_unique_persons": n_persons,
                    "subject_ids": unique_ids,
                    "splits": splits,
                },
                f,
                indent=2,
            )
    return splits


def ensure_wsc_cv_splits(
    subject_ids: list[str],
    split_path: str | Path,
    n_folds: int = 10,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load persisted WSC splits if matching `subject_ids`, else regenerate."""
    split_p = Path(split_path)
    expected_ids = sorted(list(dict.fromkeys(str(s) for s in subject_ids)))
    effective_folds = min(n_folds, len({_parse_nsrrid_and_visit(s)[0] for s in expected_ids}))

    if split_p.exists():
        with open(split_p, "r", encoding="utf-8") as f:
            payload = json.load(f)
        saved_ids = sorted(str(s) for s in payload.get("subject_ids", []))
        if (
            saved_ids == expected_ids
            and int(payload.get("n_folds", -1)) == effective_folds
            and int(payload.get("seed", -1)) == int(seed)
        ):
            return load_subject_cv_splits(split_p)

    return generate_wsc_cv_splits(
        subject_ids=expected_ids,
        n_folds=effective_folds,
        seed=seed,
        save_path=split_p,
    )
