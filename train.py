"""
End-to-End Training, Zero-Day Evaluation & Automated Response Pipeline.

Matches the full architecture in the project report (BCS076 Phase 2, CMRIT):
  Input Layer -> Data Preprocessing -> Feature Extraction
    -> Detection & Analysis (RF, SVM, XGBoost + Isolation Forest + Neural Autoencoder)
    -> Decision Module (Thresholding & Hybrid Risk Fusion)
    -> Automated Threat Response (Simulated Firewall Rules + Safeguards + Logging)
    -> Output Module (Metrics JSON, Text Report, Plots, Saved Models via Joblib)

Crucial experimental design:
  Supervised classifiers (RF, SVM, XGBoost) are trained ONLY on Benign + Known attacks
  (DoS, PortScan, BruteForce, WebAttack). Zero-day attack families
  (ZeroDay_Exfil, ZeroDay_C2Beacon, ZeroDay_SlowLoris) are STRICTLY held out until testing!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from config import (
    BENIGN_LABEL,
    DECISION_CONFIG,
    DEFAULT_DATASET_PATH,
    KNOWN_ATTACK_LABELS,
    MODELS_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    RANDOM_STATE,
    RESPONSE_CONFIG,
    ZERODAY_ATTACK_LABELS,
)
from data.generate_dataset import generate_dataset
from src.decision_engine import DecisionEngine
from src.feature_extraction import validate_and_extract_features
from src.models import build_anomaly_models, build_supervised_models
from src.preprocessing import DataPreprocessor
from src.response_engine import ThreatResponseEngine
from src.visualize import generate_all_plots


def compute_metrics(
    y_true_bin: np.ndarray,
    y_pred_bin: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin).ravel()
    is_known = np.isin(labels, KNOWN_ATTACK_LABELS)
    is_zd = np.isin(labels, ZERODAY_ATTACK_LABELS)

    return {
        "accuracy": round(float(accuracy_score(y_true_bin, y_pred_bin)), 4),
        "precision": round(float(precision_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_bin, scores)), 4),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        "known_attack_recall": round(float(y_pred_bin[is_known].mean()) if is_known.any() else 0.0, 4),
        "zeroday_recall": round(float(y_pred_bin[is_zd].mean()) if is_zd.any() else 0.0, 4),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def main(dataset_path: Path, regenerate_data: bool = False) -> None:
    t0 = time.perf_counter()

    # 1. Input Layer
    if regenerate_data or not dataset_path.exists():
        print(f"[1/7] Generating synthetic CIC-IDS2017-style network flow dataset -> {dataset_path}")
        raw_df = generate_dataset(dataset_path, seed=RANDOM_STATE)
    else:
        print(f"[1/7] Loading dataset -> {dataset_path}")
        raw_df = pd.read_csv(dataset_path)

    # 2. Preprocessing & Feature Extraction
    print("[2/7] Cleaning data & validating flow features...")
    clean_df, clean_stats = DataPreprocessor.clean_dataframe(raw_df, drop_duplicates=True)
    clean_df = validate_and_extract_features(clean_df)
    print(f"      Raw rows: {clean_stats['raw_rows']} | Clean rows: {clean_stats['clean_rows']} | "
          f"Missing handled: {clean_stats['missing_cells_before']} | Duplicates removed: {clean_stats['duplicates_removed']}")

    # Strict Zero-Day Split:
    # - Known subset (BENIGN + Known attacks) split into train (65%), val (15%), test (20%)
    # - Zero-day subset NEVER enters train or val — strictly test only!
    known_df = clean_df[clean_df["is_zeroday"] == 0].reset_index(drop=True)
    zd_df = clean_df[clean_df["is_zeroday"] == 1].reset_index(drop=True)

    train_df, temp_df = train_test_split(
        known_df, test_size=0.35, stratify=known_df["label"], random_state=RANDOM_STATE
    )
    val_df, known_test_df = train_test_split(
        temp_df, test_size=20.0 / 35.0, stratify=temp_df["label"], random_state=RANDOM_STATE
    )
    test_df = pd.concat([known_test_df, zd_df], ignore_index=True).sample(
        frac=1.0, random_state=RANDOM_STATE
    ).reset_index(drop=True)

    preprocessor = DataPreprocessor()
    X_train = preprocessor.fit_transform(train_df)
    y_train = train_df["is_attack"].to_numpy()
    X_val = preprocessor.transform(val_df)
    X_test = preprocessor.transform(test_df)
    y_test_bin = test_df["is_attack"].to_numpy()
    test_labels = test_df["label"].to_numpy()

    benign_train_mask = (train_df["label"] == BENIGN_LABEL).to_numpy()
    benign_val_mask = (val_df["label"] == BENIGN_LABEL).to_numpy()
    X_train_benign = X_train[benign_train_mask]
    X_val_benign = X_val[benign_val_mask]

    print(f"      Split -> Train: {len(train_df)} (Benign: {len(X_train_benign)}, Known Attack: {(y_train == 1).sum()}) | "
          f"Val: {len(val_df)} | Test: {len(test_df)} (Benign: {(test_labels == BENIGN_LABEL).sum()}, "
          f"Known: {np.isin(test_labels, KNOWN_ATTACK_LABELS).sum()}, "
          f"Unseen Zero-Day: {len(zd_df)})")

    # 3. Train Supervised Models (Benign + Known Attacks ONLY)
    print("[3/7] Training supervised classifiers (RandomForest, SVM, XGBoost)...")
    sup_models = build_supervised_models(RANDOM_STATE)
    sup_probs_test: dict[str, np.ndarray] = {}
    sup_preds_test: dict[str, np.ndarray] = {}
    train_times: dict[str, float] = {}

    for name, clf in sup_models.items():
        ts = time.perf_counter()
        clf.fit(X_train, y_train)
        train_times[name] = round(time.perf_counter() - ts, 3)
        prob = clf.predict_proba(X_test)[:, 1]
        sup_probs_test[name] = prob
        sup_preds_test[name] = (prob >= DECISION_CONFIG["supervised_attack_threshold"]).astype(int)
        print(f"      - {name} trained in {train_times[name]:.2f}s")

    # 4. Train Unsupervised Anomaly Detectors (BENIGN ONLY)
    print("[4/7] Training anomaly detectors (IsolationForest, Neural Autoencoder) on benign baseline...")
    iforest, autoencoder = build_anomaly_models(RANDOM_STATE)

    ts = time.perf_counter()
    iforest.fit(X_train_benign)
    train_times["IsolationForest"] = round(time.perf_counter() - ts, 3)

    ts = time.perf_counter()
    autoencoder.fit(X_train_benign)
    train_times["Autoencoder"] = round(time.perf_counter() - ts, 3)
    print(f"      - IsolationForest trained in {train_times['IsolationForest']:.2f}s")
    print(f"      - NeuralAutoencoder trained in {train_times['Autoencoder']:.2f}s "
          f"({len(autoencoder.loss_curve_)} epochs, final loss={autoencoder.loss_curve_[-1]:.5f})")

    # Invert decision_function so higher score == more anomalous
    if_val_benign = -iforest.decision_function(X_val_benign)
    if_test_raw = -iforest.decision_function(X_test)
    ae_val_benign = autoencoder.reconstruction_error(X_val_benign)
    ae_test_err = autoencoder.reconstruction_error(X_test)

    # 5. Calibrate & Run Hybrid Decision Engine
    print("[5/7] Calibrating Hybrid Decision Engine & evaluating test set...")
    decision_engine = DecisionEngine(DECISION_CONFIG)
    decision_engine.calibrate(if_val_benign, ae_val_benign)

    # Use XGBoost probability as primary supervised signal for the Hybrid System
    hybrid_out = decision_engine.evaluate(
        sup_prob=sup_probs_test["XGBoost"],
        iforest_score=if_test_raw,
        ae_error=ae_test_err,
    )

    if_pred = (if_test_raw >= decision_engine.iforest_threshold_).astype(int)
    ae_pred = (ae_test_err >= decision_engine.ae_threshold_).astype(int)

    all_preds = {
        "RandomForest": sup_preds_test["RandomForest"],
        "SVM": sup_preds_test["SVM"],
        "XGBoost": sup_preds_test["XGBoost"],
        "IsolationForest": if_pred,
        "Autoencoder": ae_pred,
        "HybridSystem": hybrid_out["is_alert"],
    }
    all_scores = {
        "RandomForest": sup_probs_test["RandomForest"],
        "SVM": sup_probs_test["SVM"],
        "XGBoost": sup_probs_test["XGBoost"],
        "IsolationForest": hybrid_out["iforest_norm"],
        "Autoencoder": hybrid_out["autoencoder_norm"],
        "HybridSystem": hybrid_out["risk_score"],
    }

    model_metrics = {
        name: compute_metrics(y_test_bin, all_preds[name], all_scores[name], test_labels)
        for name in all_preds
    }

    # Per-class recall table
    attack_classes = KNOWN_ATTACK_LABELS + ZERODAY_ATTACK_LABELS
    per_class_recall: dict[str, dict[str, float]] = {}
    for name, pred in all_preds.items():
        per_class_recall[name] = {
            cls: round(float(pred[test_labels == cls].mean()), 4)
            for cls in attack_classes
            if (test_labels == cls).any()
        }

    # 6. Automated Threat Response on test traffic
    print("[6/7] Running Automated Threat Response engine (safe dry-run mode)...")
    responder = ThreatResponseEngine(RESPONSE_CONFIG, OUTPUTS_DIR / "incident_alerts.log")
    for idx, row in test_df.iterrows():
        dec = {
            "threat_class": hybrid_out["threat_class"][idx],
            "threat_source": hybrid_out["threat_source"][idx],
            "severity": hybrid_out["severity"][idx],
            "risk_score": float(hybrid_out["risk_score"][idx]),
        }
        responder.respond(row.to_dict(), dec)

    responder.export_artifacts(
        OUTPUTS_DIR / "incident_events.json",
        OUTPUTS_DIR / "firewall_rules.json",
    )
    resp_summary = responder.summary()

    # 7. Save Models, Metrics, Visualizations & Report
    print("[7/7] Saving trained models (joblib), metrics JSON, plots & security report...")
    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.joblib")
    joblib.dump(sup_models["RandomForest"], MODELS_DIR / "random_forest.joblib")
    joblib.dump(sup_models["SVM"], MODELS_DIR / "svm.joblib")
    joblib.dump(sup_models["XGBoost"], MODELS_DIR / "xgboost.joblib")
    joblib.dump(iforest, MODELS_DIR / "isolation_forest.joblib")
    joblib.dump(autoencoder, MODELS_DIR / "autoencoder.joblib")
    joblib.dump(decision_engine, MODELS_DIR / "decision_engine.joblib")

    xgb_importances = sup_models["XGBoost"].feature_importances_
    saved_plots = generate_all_plots(
        plots_dir=PLOTS_DIR,
        model_metrics=model_metrics,
        roc_data=all_scores,
        y_test_binary=y_test_bin,
        preds_map=all_preds,
        ae_errors=ae_test_err,
        ae_threshold=decision_engine.ae_threshold_,
        test_labels=test_labels,
        per_class_recall=per_class_recall,
        feature_names=preprocessor.feature_names_out_,
        feature_importances=xgb_importances,
        response_summary=resp_summary,
    )

    # Top feature importances for dashboard/report
    top_feat_idx = np.argsort(xgb_importances)[::-1][:12]
    top_features = [
        {"feature": preprocessor.feature_names_out_[i], "importance": round(float(xgb_importances[i]), 4)}
        for i in top_feat_idx
    ]

    # Sample reconstruction error histogram values for interactive UI
    ae_sample_df = pd.DataFrame({
        "label": test_labels,
        "ae_error": np.round(ae_test_err, 4),
        "risk_score": hybrid_out["risk_score"],
        "threat_class": hybrid_out["threat_class"],
    })
    ae_summary_by_class = {}
    for cls in [BENIGN_LABEL] + attack_classes:
        sub = ae_sample_df[ae_sample_df["label"] == cls]["ae_error"]
        if len(sub) > 0:
            ae_summary_by_class[cls] = {
                "mean": round(float(sub.mean()), 3),
                "median": round(float(sub.median()), 3),
                "p95": round(float(sub.quantile(0.95)), 3),
            }

    total_time = round(time.perf_counter() - t0, 2)
    payload = {
        "project": "AI-Powered Zero-Day Cyberattack Detection and Automated Threat Response System",
        "dataset": {
            "path": str(dataset_path.name),
            "type": "Synthetic CIC-IDS2017 / UNSW-NB15-style network flow benchmark",
            "cleaning": clean_stats,
            "class_distribution": clean_df["label"].value_counts().to_dict(),
            "split": {
                "train_total": int(len(train_df)),
                "train_benign": int(len(X_train_benign)),
                "train_known_attack": int((y_train == 1).sum()),
                "val_total": int(len(val_df)),
                "test_total": int(len(test_df)),
                "test_benign": int((test_labels == BENIGN_LABEL).sum()),
                "test_known_attack": int(np.isin(test_labels, KNOWN_ATTACK_LABELS).sum()),
                "test_zeroday_attack": int(len(zd_df)),
            },
        },
        "thresholds": {
            "iforest_threshold": round(decision_engine.iforest_threshold_, 4),
            "autoencoder_threshold": round(decision_engine.ae_threshold_, 4),
            "supervised_attack_threshold": DECISION_CONFIG["supervised_attack_threshold"],
            "risk_suspicious_threshold": DECISION_CONFIG["risk_suspicious_threshold"],
            "risk_malicious_threshold": DECISION_CONFIG["risk_malicious_threshold"],
            "severity_critical_threshold": DECISION_CONFIG["severity_critical_threshold"],
        },
        "training_times_sec": train_times,
        "autoencoder_loss_curve": [round(v, 5) for v in autoencoder.loss_curve_],
        "model_metrics": model_metrics,
        "per_class_recall": per_class_recall,
        "top_features": top_features,
        "ae_error_by_class": ae_summary_by_class,
        "response_summary": resp_summary,
        "plots": saved_plots,
        "total_pipeline_seconds": total_time,
    }

    metrics_path = OUTPUTS_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Human-readable security report
    report_lines = [
        "=" * 78,
        "AI-POWERED ZERO-DAY CYBERATTACK DETECTION & AUTOMATED THREAT RESPONSE SYSTEM",
        "Evaluation & Automated Response Report (CMRIT - BCS076 Phase 2)",
        "=" * 78,
        f"Dataset          : {dataset_path.name} ({payload['dataset']['type']})",
        f"Clean Flows      : {clean_stats['clean_rows']} (duplicates removed: {clean_stats['duplicates_removed']}, missing imputed: {clean_stats['missing_cells_before']})",
        f"Train Split      : {len(train_df)} flows (Benign + Known Attacks ONLY — ZERO Zero-Day exposure)",
        f"Test Split       : {len(test_df)} flows (Benign: {payload['dataset']['split']['test_benign']}, Known: {payload['dataset']['split']['test_known_attack']}, Unseen Zero-Day: {len(zd_df)})",
        f"Total Runtime    : {total_time:.2f}s",
        "",
        "MODEL PERFORMANCE COMPARISON (Combined Test Set)",
        "-" * 78,
        f"{'Model':<17} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7} {'FPR':>7} {'KnownRec':>9} {'ZD_Rec':>8}",
        "-" * 78,
    ]
    for name, m in model_metrics.items():
        report_lines.append(
            f"{name:<17} {m['accuracy']*100:>6.2f}% {m['precision']*100:>6.2f}% {m['recall']*100:>6.2f}% "
            f"{m['f1_score']*100:>6.2f}% {m['roc_auc']:>7.4f} {m['false_positive_rate']*100:>6.2f}% "
            f"{m['known_attack_recall']*100:>8.2f}% {m['zeroday_recall']*100:>7.2f}%"
        )
    report_lines += [
        "",
        "PER-ATTACK-FAMILY DETECTION RATE (RECALL)",
        "-" * 78,
        f"{'Attack Family':<20} {'XGBoost':>10} {'IsoForest':>11} {'AutoEnc':>10} {'HybridSys':>11}",
        "-" * 78,
    ]
    for cls in attack_classes:
        report_lines.append(
            f"{cls:<20} {per_class_recall['XGBoost'][cls]*100:>9.2f}% "
            f"{per_class_recall['IsolationForest'][cls]*100:>10.2f}% "
            f"{per_class_recall['Autoencoder'][cls]*100:>9.2f}% "
            f"{per_class_recall['HybridSystem'][cls]*100:>10.2f}%"
        )
    report_lines += [
        "",
        "AUTOMATED THREAT RESPONSE SUMMARY (Simulated Safe Mode)",
        "-" * 78,
        f"Total Security Alerts Generated : {resp_summary['total_alerts']}",
        f"Unique Malicious IPs Blocked    : {resp_summary['unique_blocked_ips']}",
        f"Unique Suspicious IPs Throttled : {resp_summary['unique_rate_limited_ips']}",
        f"Severity Breakdown              : {resp_summary['severity_counts']}",
        f"Detection Source Attribution    : {resp_summary['source_counts']}",
        f"Response Action Breakdown       : {resp_summary['action_counts']}",
        "",
        f"Saved Models : {MODELS_DIR}",
        f"Saved Plots  : {PLOTS_DIR} ({len(saved_plots)} charts)",
        f"Alert Logs   : {OUTPUTS_DIR / 'incident_alerts.log'}",
        f"FW Rules     : {OUTPUTS_DIR / 'firewall_rules.json'}",
        "=" * 78,
    ]
    report_text = "\n".join(report_lines)
    (OUTPUTS_DIR / "security_report.txt").write_text(report_text, encoding="utf-8")

    print("\n" + report_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Zero-Day Cyberattack Detection & Response System")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Path to CSV flow dataset")
    parser.add_argument("--regenerate", action="store_true", help="Regenerate synthetic dataset")
    args = parser.parse_args()
    main(args.dataset, regenerate_data=args.regenerate)
