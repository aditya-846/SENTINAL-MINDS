"""
SentinelMind - federated/aggregator.py
Federated Learning: Central Aggregator (FedAvg)

Collects model update files from all local nodes and produces a
globally aggregated model. Each node's contribution is weighted by
the number of training samples it used (weighted FedAvg).

PRIVACY GUARANTEE:
  This script never sees raw student data.
  It only reads the JSON update files produced by local_trainer.py.

Based on: McMahan et al. (2017) - "Communication-Efficient Learning of
Deep Networks from Decentralized Data"

USAGE:
    # First run local trainers on each node:
    python federated/local_trainer.py --node lms
    python federated/local_trainer.py --node campus
    python federated/local_trainer.py --node social

    # Then aggregate:
    python federated/aggregator.py
"""

import os
import sys
import json
import argparse
from glob import glob
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# FedAvg core
# ---------------------------------------------------------------------------
def fedavg_aggregate(updates: list) -> dict:
    """
    Weighted average of model updates from all nodes.
    Weight for each node = node_samples / total_samples_across_all_nodes.

    This implements Algorithm 1 from McMahan et al. (2017).

    Args:
        updates: List of update dicts loaded from *_update.json files.

    Returns:
        Aggregated global model parameters dict.
    """
    if not updates:
        raise ValueError("No updates to aggregate")

    total_samples = sum(u.get("n_samples_trained", 1) for u in updates)
    weights = [u.get("n_samples_trained", 1) / total_samples for u in updates]

    print(f"\n[Aggregator] Aggregating {len(updates)} node(s)")
    print(f"[Aggregator] Total training samples: {total_samples:,}")
    for u, w in zip(updates, weights):
        print(f"  {u['node_name']:10s}  {u['n_samples_trained']:5d} samples  "
              f"weight={w:.3f}  threshold={u['threshold_offset']:.4f}")

    # Weighted average of decision threshold offsets
    global_threshold = sum(
        u["threshold_offset"] * w for u, w in zip(updates, weights)
    )

    # Unified feature importance map across all nodes
    global_importance: dict = {}
    for u, w in zip(updates, weights):
        for feat, imp in zip(u.get("feature_cols", []),
                             u.get("feature_importance", [])):
            global_importance[feat] = global_importance.get(feat, 0.0) + imp * w

    total_imp = sum(global_importance.values())
    if total_imp > 0:
        global_importance = {
            k: round(v / total_imp, 4)
            for k, v in global_importance.items()
        }

    # Sort by importance descending
    global_importance = dict(
        sorted(global_importance.items(), key=lambda x: x[1], reverse=True)
    )

    # Weighted average of scaler stats for features common to ALL nodes
    all_feature_sets = [set(u.get("feature_cols", [])) for u in updates]
    common = set.intersection(*all_feature_sets) if all_feature_sets else set()

    scaler_means, scaler_scales = {}, {}
    for feat in common:
        wm, ws = 0.0, 0.0
        for u, w in zip(updates, weights):
            cols = u.get("feature_cols", [])
            if feat in cols:
                idx = cols.index(feat)
                wm += u["scaler"]["mean"][idx]  * w
                ws += u["scaler"]["scale"][idx] * w
        scaler_means[feat]  = round(wm, 6)
        scaler_scales[feat] = round(ws, 6)

    return {
        "model_version":      f"fedavg_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "timestamp":          datetime.now().isoformat(),
        "algorithm":          "FedAvg",
        "reference":          "McMahan et al. (2017)",
        "n_nodes":            len(updates),
        "node_names":         [u["node_name"] for u in updates],
        "total_samples":      total_samples,
        "global_threshold":   round(global_threshold, 6),
        "global_feature_importance": global_importance,
        "global_scaler":      {"mean": scaler_means, "scale": scaler_scales},
        "node_weights":       {u["node_name"]: round(w, 4)
                               for u, w in zip(updates, weights)},
    }


# ---------------------------------------------------------------------------
# Utility: apply global threshold to a raw Isolation Forest score
# ---------------------------------------------------------------------------
def apply_global_threshold(global_model: dict, raw_score: float) -> float:
    """
    Normalize a raw Isolation Forest score to [0, 1] using the
    globally aggregated threshold.

    Use this in inference.py when a federated global model is available
    instead of the hardcoded score calibration.

    Args:
        global_model: dict loaded from federated/global/global_model.json
        raw_score:    output of model.score_samples() for one student

    Returns:
        risk_score in [0.0 (safe), 1.0 (high risk)]
    """
    threshold = global_model.get("global_threshold", -0.44)
    score_min = threshold - 0.30   # deep anomaly zone
    score_max = threshold + 0.08   # normal zone

    # Clip to [0, 1]
    risk = (raw_score - score_max) / (score_min - score_max)
    return float(max(0.0, min(1.0, risk)))


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def run_aggregation(
    updates_dir: str = "federated/updates",
    output_dir:  str = "federated/global",
    n_rounds:    int = 1,
) -> dict:
    """
    Load all *_update.json files and aggregate them.
    Supports multiple FL rounds (simulates iterative convergence).

    Args:
        updates_dir: Directory containing node update JSON files.
        output_dir:  Where to save the global model JSON.
        n_rounds:    Number of aggregation rounds to simulate.

    Returns:
        Final aggregated model dict.
    """
    os.makedirs(output_dir, exist_ok=True)

    update_files = glob(os.path.join(updates_dir, "*_update.json"))
    if not update_files:
        raise FileNotFoundError(
            f"No update files found in '{updates_dir}'.\n"
            "Run local_trainer.py on at least one node first."
        )

    print(f"\n[Aggregator] Found {len(update_files)} update file(s):")
    for f in update_files:
        print(f"  {os.path.basename(f)}")

    updates = []
    for path in update_files:
        with open(path) as f:
            updates.append(json.load(f))

    result = None
    for rnd in range(1, n_rounds + 1):
        print(f"\n[Aggregator] === Round {rnd}/{n_rounds} ===")
        result = fedavg_aggregate(updates)
        result["round"] = rnd

    # Save global model
    out_path = os.path.join(output_dir, "global_model.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    _print_report(result)
    print(f"\n[Aggregator] Global model saved -> {out_path}")
    return result


def _print_report(result: dict):
    print("\n" + "=" * 55)
    print("  SentinelMind Federated Aggregation Report")
    print("=" * 55)
    print(f"  Model   : {result['model_version']}")
    print(f"  Nodes   : {', '.join(result['node_names'])}")
    print(f"  Samples : {result['total_samples']:,}")
    print(f"  Threshold: {result['global_threshold']:.4f}")
    print(f"\n  Node weights:")
    for node, w in result["node_weights"].items():
        bar = "█" * int(w * 28)
        print(f"    {node:12s} {bar} {w:.1%}")
    print(f"\n  Top 8 features by global importance:")
    for feat, imp in list(result["global_feature_importance"].items())[:8]:
        bar = "█" * int(imp * 60)
        print(f"    {feat:42s} {bar} {imp:.3f}")
    print("=" * 55)


# ---------------------------------------------------------------------------
# Demo data generator (creates synthetic node updates for testing)
# ---------------------------------------------------------------------------
def _create_demo_updates(updates_dir: str):
    """Write synthetic node update files so the aggregator can be demoed."""
    os.makedirs(updates_dir, exist_ok=True)
    nodes = [
        {
            "node_name":           "lms",
            "n_samples_trained":   3200,
            "threshold_offset":    -0.4412,
            "feature_cols":        ["gpa", "attendance_rate", "lms_logins_per_week", "grade_trend_slope"],
            "feature_importance":  [0.35, 0.28, 0.22, 0.15],
            "scaler":              {"mean": [2.9, 0.82, 7.5, 0.01], "scale": [0.5, 0.10, 2.8, 0.06]},
            "estimator_sizes":     [142, 138, 145, 140, 139],
            "n_estimators":        100,
            "timestamp":           datetime.now().isoformat(),
            "data_fingerprint":    "a1b2c3d4e5f60001",
        },
        {
            "node_name":           "campus",
            "n_samples_trained":   2800,
            "threshold_offset":    -0.4388,
            "feature_cols":        ["dining_swipes_per_week", "library_visits_per_week", "gym_visits_per_week"],
            "feature_importance":  [0.45, 0.35, 0.20],
            "scaler":              {"mean": [9.8, 3.2, 2.4], "scale": [2.5, 1.4, 1.2]},
            "estimator_sizes":     [138, 141, 144, 136, 142],
            "n_estimators":        100,
            "timestamp":           datetime.now().isoformat(),
            "data_fingerprint":    "b2c3d4e5f6a70002",
        },
        {
            "node_name":           "social",
            "n_samples_trained":   1500,
            "threshold_offset":    -0.4501,
            "feature_cols":        ["peer_interaction_score", "avg_email_response_hours", "club_participation_count"],
            "feature_importance":  [0.55, 0.28, 0.17],
            "scaler":              {"mean": [6.3, 19.2, 1.8], "scale": [1.6, 8.5, 1.1]},
            "estimator_sizes":     [140, 137, 143, 141, 138],
            "n_estimators":        100,
            "timestamp":           datetime.now().isoformat(),
            "data_fingerprint":    "c3d4e5f6a7b80003",
        },
    ]
    for node in nodes:
        path = os.path.join(updates_dir, f"{node['node_name']}_update.json")
        with open(path, "w") as f:
            json.dump(node, f, indent=2)
        print(f"  Created demo update: {os.path.basename(path)}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SentinelMind - Federated Aggregator"
    )
    parser.add_argument("--updates_dir", default="federated/updates",
                        help="Directory with node update JSON files")
    parser.add_argument("--output_dir",  default="federated/global",
                        help="Where to save global_model.json")
    parser.add_argument("--rounds",      default=1, type=int,
                        help="Number of FL aggregation rounds")
    args = parser.parse_args()

    update_files = glob(os.path.join(args.updates_dir, "*_update.json"))
    if not update_files:
        print("\n[Demo] No update files found - creating synthetic demo updates...")
        _create_demo_updates(args.updates_dir)

    run_aggregation(
        updates_dir=args.updates_dir,
        output_dir=args.output_dir,
        n_rounds=args.rounds,
    )
