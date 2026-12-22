"""
Real-Time Network Flow Detection & Automated Response Replay CLI.
(Report Section 1.5.6 - Real-Time Detection & Section 1.5.8 - Alert and Output)

Loads saved joblib models and streams a balanced sample of Benign, Known Attack,
and Unseen Zero-Day flows through the full detection + decision + response pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from config import (
    DEFAULT_DATASET_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    RESPONSE_CONFIG,
)
from src.feature_extraction import validate_and_extract_features
from src.response_engine import ThreatResponseEngine


def run_replay(dataset_path: Path, n_samples: int = 24) -> list[dict]:
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    xgb_model = joblib.load(MODELS_DIR / "xgboost.joblib")
    iforest = joblib.load(MODELS_DIR / "isolation_forest.joblib")
    autoencoder = joblib.load(MODELS_DIR / "autoencoder.joblib")
    decision_engine = joblib.load(MODELS_DIR / "decision_engine.joblib")

    df = pd.read_csv(dataset_path)
    df = validate_and_extract_features(df)

    # Pick a balanced mix so the live demo visibly shows Benign, Known & Zero-Day flows
    sampled_parts = []
    for label, count in [
        ("BENIGN", 8),
        ("DoS", 3),
        ("PortScan", 2),
        ("BruteForce", 2),
        ("WebAttack", 2),
        ("ZeroDay_Exfil", 3),
        ("ZeroDay_C2Beacon", 2),
        ("ZeroDay_SlowLoris", 2),
    ]:
        sub = df[df["label"] == label]
        if len(sub) > 0:
            sampled_parts.append(sub.sample(min(count, len(sub)), random_state=RANDOM_STATE))

    stream_df = pd.concat(sampled_parts, ignore_index=True).sample(
        frac=1.0, random_state=RANDOM_STATE + 7
    ).head(n_samples).reset_index(drop=True)

    X_stream = preprocessor.transform(stream_df)
    sup_probs = xgb_model.predict_proba(X_stream)[:, 1]
    if_scores = -iforest.decision_function(X_stream)
    ae_errors = autoencoder.reconstruction_error(X_stream)
    decisions = decision_engine.evaluate(sup_probs, if_scores, ae_errors)

    responder = ThreatResponseEngine(RESPONSE_CONFIG, OUTPUTS_DIR / "realtime_alerts.log")

    print("\n" + "=" * 108)
    print("REAL-TIME FLOW MONITORING & AUTOMATED THREAT RESPONSE STREAM")
    print("=" * 108)
    print(f"{'#':>2} {'Source IP':<16} {'Dst:Port':<16} {'GroundTruth':<18} {'SupProb':>7} {'AE_MSE':>8} "
          f"{'Risk':>6} {'Verdict':<11} {'Action'}")
    print("-" * 108)

    trace: list[dict] = []
    for i, row in stream_df.iterrows():
        dec = {
            "threat_class": str(decisions["threat_class"][i]),
            "threat_source": str(decisions["threat_source"][i]),
            "severity": str(decisions["severity"][i]),
            "risk_score": float(decisions["risk_score"][i]),
        }
        resp = responder.respond(row.to_dict(), dec)
        dst = f"{row['dst_ip']}:{row['dst_port']}"
        print(
            f"{i+1:>2} {row['src_ip']:<16} {dst:<16} {row['label']:<18} "
            f"{sup_probs[i]:>7.3f} {ae_errors[i]:>8.2f} {dec['risk_score']:>6.3f} "
            f"{dec['threat_class']:<11} {resp['action']}"
        )
        trace.append({
            "seq": i + 1,
            "timestamp": str(row.get("timestamp", "")),
            "src_ip": str(row["src_ip"]),
            "dst_ip": str(row["dst_ip"]),
            "dst_port": int(row["dst_port"]),
            "protocol_type": str(row["protocol_type"]),
            "ground_truth": str(row["label"]),
            "supervised_prob": round(float(sup_probs[i]), 4),
            "iforest_score": round(float(if_scores[i]), 4),
            "ae_mse": round(float(ae_errors[i]), 4),
            "risk_score": round(dec["risk_score"], 4),
            "threat_class": dec["threat_class"],
            "threat_source": dec["threat_source"],
            "severity": dec["severity"],
            "action": resp["action"],
            "note": resp["note"],
        })

    print("-" * 108)
    print(f"Stream completed: {len(trace)} flows analyzed | "
          f"{sum(1 for t in trace if t['threat_class'] != 'NORMAL')} alerts raised | "
          f"{len(responder.blocked_ips)} unique IPs auto-blocked (dry-run)")

    out_path = OUTPUTS_DIR / "realtime_replay.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(trace, f, indent=2)
    return trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time replay detector")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--samples", type=int, default=24)
    args = parser.parse_args()
    run_replay(args.dataset, n_samples=args.samples)
