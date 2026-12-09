"""Deterministic, leak-free dataset preparation and disk caching for Stage 2 models."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from ..config import COMMON_SUPPORT_RANGE, DEFAULT_DATASET_PATH, RANDOM_SEED, RISK_SET_RATIO, VITAL_SIGNS
from ..data_validation import load_and_validate_dataset
from ..graph_builder import build_comparable_graph
from ..models.features import (
    build_feature_matrix_and_names,
    build_rnn_sequence_tensor,
    fit_clinical_summary_stats,
)
from ..preprocessing import fit_causal_training_stats, preprocess_window_causal
from ..sampling import (
    SampleCoordinate,
    compute_prediction_targets,
    extract_comparable_raw_windows,
    sample_causal_rolling_coordinates,
    sample_risk_set_matched_coordinates,
)
from ..splitting import create_unified_patient_splits


@dataclass
class SplitDataBundle:
    """Prepared leak-free multi-modal representation for a single split."""

    split_name: str
    coords: List[SampleCoordinate]
    labels: np.ndarray
    patient_ids: np.ndarray
    pred_indices: np.ndarray
    graphs: List[Any]
    rnn_sequences: np.ndarray
    clinical_9d: np.ndarray
    clinical_9d_names: List[str]
    tabular_all: Optional[np.ndarray] = None
    tabular_all_names: Optional[List[str]] = None
    shortcut_features: Optional[Dict[str, tuple[np.ndarray, List[str]]]] = None


@dataclass
class Stage2DatasetBundle:
    """Container holding prepared Train/Val (and optionally locked Test) bundles."""

    lookback_hours: int
    regime: str
    vital_train_stats: Dict[str, Any]
    clinical_train_stats: Dict[str, Any]
    first_pos_idx_by_patient: Dict[int, Optional[int]]
    split_hashes: Dict[str, str]
    train: SplitDataBundle
    val: SplitDataBundle
    test: Optional[SplitDataBundle] = None
    test_locked: bool = True


def _build_split_bundle(
    split_name: str,
    grp_by_pid: Dict[int, pd.DataFrame],
    coords: Sequence[SampleCoordinate],
    vital_stats: Dict[str, Any],
    clin_stats: Dict[str, Any],
    lookback_hours: int,
    include_tabular_all: bool = True,
    include_shortcuts: bool = False,
) -> SplitDataBundle:
    graphs = []
    for c in coords:
        p_df = grp_by_pid[c.patient_id]
        raw_w = extract_comparable_raw_windows(p_df, c.pred_idx, (lookback_hours,), VITAL_SIGNS)[lookback_hours]["raw"]
        prep = preprocess_window_causal(raw_w, vital_stats, lookback_hours=lookback_hours)
        g = build_comparable_graph(prep, lookback_hours=lookback_hours, label=c.label)
        graphs.append(g)

    rnn_seqs = build_rnn_sequence_tensor(grp_by_pid, coords, vital_stats, lookback_hours=lookback_hours)
    clin9, clin9_names = build_feature_matrix_and_names(
        grp_by_pid, coords, vital_stats, clin_stats, lookback_hours=lookback_hours, feature_mode="hybrid_clinical_9d"
    )

    tab_all, tab_names = (None, None)
    if include_tabular_all:
        tab_all, tab_names = build_feature_matrix_and_names(
            grp_by_pid, coords, vital_stats, clin_stats, lookback_hours=lookback_hours, feature_mode="tabular_all"
        )

    shortcuts: Optional[Dict[str, tuple[np.ndarray, List[str]]]] = None
    if include_shortcuts:
        shortcuts = {}
        for mode in ("missingness_only", "time_only", "vital_values_only", "clinical_summary_only"):
            shortcuts[mode] = build_feature_matrix_and_names(
                grp_by_pid, coords, vital_stats, clin_stats, lookback_hours=lookback_hours, feature_mode=mode
            )

    labels = np.array([c.label for c in coords], dtype=int)
    pids = np.array([c.patient_id for c in coords], dtype=int)
    pred_idx = np.array([c.pred_idx for c in coords], dtype=int)

    return SplitDataBundle(
        split_name=split_name,
        coords=list(coords),
        labels=labels,
        patient_ids=pids,
        pred_indices=pred_idx,
        graphs=graphs,
        rnn_sequences=rnn_seqs,
        clinical_9d=clin9,
        clinical_9d_names=clin9_names,
        tabular_all=tab_all,
        tabular_all_names=tab_names,
        shortcut_features=shortcuts,
    )


def _subsample_coords_preserving_classes(
    coords: Sequence[SampleCoordinate],
    max_windows: Optional[int],
    seed: int,
) -> List[SampleCoordinate]:
    if max_windows is None or len(coords) <= max_windows:
        return list(coords)
    pos = [c for c in coords if c.label == 1]
    neg = [c for c in coords if c.label == 0]
    rng = np.random.default_rng(seed)
    n_pos_keep = min(len(pos), max(5, int(round(max_windows * 0.25))))
    n_neg_keep = max(5, max_windows - n_pos_keep)
    idx_p = sorted(rng.choice(len(pos), size=min(len(pos), n_pos_keep), replace=False).tolist())
    idx_n = sorted(rng.choice(len(neg), size=min(len(neg), n_neg_keep), replace=False).tolist())
    subset = [pos[i] for i in idx_p] + [neg[i] for i in idx_n]
    subset.sort(key=lambda c: (c.patient_id, c.pred_idx))
    return subset


def prepare_stage2_datasets(
    df: Optional[pd.DataFrame] = None,
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    lookback_hours: int = 12,
    regime: str = "risk_set_matched",
    seed: int = RANDOM_SEED,
    include_tabular_all: bool = True,
    include_shortcuts: bool = False,
    allow_locked_test: bool = False,
    max_train_windows: Optional[int] = None,
    max_val_windows: Optional[int] = None,
    cache_dir: Optional[Path | str] = None,
) -> Stage2DatasetBundle:
    """Prepare or load cached leak-free Stage 2 Train/Val (and gated Test) bundles.

    NOTE ON PRIVACY: Disk cache files store tensorized model inputs ONLY for local
    acceleration (never committed to Git). Test remains locked (`test=None`,
    `test_locked=True`) unless `allow_locked_test=True` is explicitly set.
    """
    cache_file: Optional[Path] = None
    if cache_dir is not None:
        key_payload = json.dumps({
            "lookback_hours": lookback_hours,
            "regime": regime,
            "seed": seed,
            "include_tabular_all": include_tabular_all,
            "include_shortcuts": include_shortcuts,
            "allow_locked_test": allow_locked_test,
            "max_train_windows": max_train_windows,
            "max_val_windows": max_val_windows,
        }, sort_keys=True)
        digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:12]
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cache_file = cdir / f"stage2_w{lookback_hours}_{regime}_{digest}.pt"
        if cache_file.exists():
            return torch.load(cache_file, weights_only=False)

    if df is None:
        df, _ = load_and_validate_dataset(dataset_path)

    splits = create_unified_patient_splits(df, seed=seed)
    vital_stats = fit_causal_training_stats(df, splits.train_pids, VITAL_SIGNS)
    clin_stats = fit_clinical_summary_stats(df, splits.train_pids)
    grp_by_pid = {int(pid): g for pid, g in df.groupby("Patient_ID", sort=False)}
    fpos_map = compute_prediction_targets(df)

    def _sample(pids: set[int]) -> List[SampleCoordinate]:
        if regime == "risk_set_matched":
            coords, _ = sample_risk_set_matched_coordinates(
                df,
                pids,
                k_controls=RISK_SET_RATIO,
                min_pred_idx=COMMON_SUPPORT_RANGE[0],
                max_pred_idx=COMMON_SUPPORT_RANGE[1],
                seed=seed,
            )
            return coords
        if regime == "causal_rolling":
            coords, _ = sample_causal_rolling_coordinates(
                df,
                pids,
                min_pred_idx=COMMON_SUPPORT_RANGE[0],
                max_pred_idx=COMMON_SUPPORT_RANGE[1],
            )
            return coords
        if regime == "causal_rolling_full":
            coords, _ = sample_causal_rolling_coordinates(
                df, pids, min_pred_idx=COMMON_SUPPORT_RANGE[0], max_pred_idx=None
            )
            return coords
        raise ValueError(f"Unsupported regime={regime}")

    train_coords = _subsample_coords_preserving_classes(_sample(splits.train_pids), max_train_windows, seed)
    val_coords = _subsample_coords_preserving_classes(_sample(splits.val_pids), max_val_windows, seed + 1)

    train_bundle = _build_split_bundle(
        "train", grp_by_pid, train_coords, vital_stats, clin_stats, lookback_hours, include_tabular_all, include_shortcuts
    )
    val_bundle = _build_split_bundle(
        "val", grp_by_pid, val_coords, vital_stats, clin_stats, lookback_hours, include_tabular_all, include_shortcuts
    )

    test_bundle: Optional[SplitDataBundle] = None
    if allow_locked_test:
        test_coords = _sample(splits.test_pids)
        test_bundle = _build_split_bundle(
            "test", grp_by_pid, test_coords, vital_stats, clin_stats, lookback_hours, include_tabular_all, include_shortcuts
        )

    bundle = Stage2DatasetBundle(
        lookback_hours=lookback_hours,
        regime=regime,
        vital_train_stats=vital_stats,
        clinical_train_stats=clin_stats,
        first_pos_idx_by_patient=fpos_map,
        split_hashes=splits.split_hashes,
        train=train_bundle,
        val=val_bundle,
        test=test_bundle,
        test_locked=not allow_locked_test,
    )

    if cache_file is not None:
        torch.save(bundle, cache_file)

    return bundle
