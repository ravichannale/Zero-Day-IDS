"""
Decision Module (Report Sections 1.5.7, 3.2 Fig 3.1, 3.3.6).

Fuses:
  - Supervised classifier attack probability (known attack patterns)
  - Isolation Forest anomaly score (statistical isolation from normal traffic)
  - Neural Autoencoder reconstruction error MSE (deep behavioral deviation)

Outputs:
  - threat_class: "NORMAL", "SUSPICIOUS", or "MALICIOUS"
  - threat_source: "BENIGN", "KNOWN_SIGNATURE_ML", "ZERO_DAY_ANOMALY", or "HYBRID_HIGH_CONF"
  - risk_score: continuous score in [0, 1]
  - severity: "LOW", "MEDIUM", "HIGH", or "CRITICAL"
"""

from __future__ import annotations

import numpy as np


class DecisionEngine:
    """Calibrated rule + weighted-fusion decision engine for hybrid threat assessment."""

    def __init__(self, config: dict) -> None:
        self.cfg = dict(config)
        self.iforest_threshold_: float = 0.0
        self.iforest_scale_: float = 1.0
        self.ae_threshold_: float = 0.0
        self.ae_scale_: float = 1.0

    def calibrate(self, iforest_scores_benign: np.ndarray, ae_errors_benign: np.ndarray) -> None:
        """
        Calibrate anomaly thresholds strictly on held-out benign validation flows
        so the false-positive rate stays controlled (~4% per detector).
        """
        q_if = float(self.cfg.get("iforest_quantile", 0.96))
        q_ae = float(self.cfg.get("autoencoder_quantile", 0.96))

        self.iforest_threshold_ = float(np.quantile(iforest_scores_benign, q_if))
        self.iforest_scale_ = float(max(np.std(iforest_scores_benign), 1e-4))

        self.ae_threshold_ = float(np.quantile(ae_errors_benign, q_ae))
        self.ae_scale_ = float(max(np.std(ae_errors_benign), 1e-4))

    def _normalize_anomaly(self, raw: np.ndarray, threshold: float, scale: float) -> np.ndarray:
        """Smoothly map raw anomaly scores onto [0, 1] centered at ~0.55 on the threshold."""
        z = (raw - threshold) / (scale * 1.5)
        return 1.0 / (1.0 + np.exp(-np.clip(z + 0.2, -20.0, 20.0)))

    def evaluate(
        self,
        sup_prob: np.ndarray,
        iforest_score: np.ndarray,
        ae_error: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Evaluate hybrid risk, threat class, source attribution, and severity."""
        norm_if = self._normalize_anomaly(iforest_score, self.iforest_threshold_, self.iforest_scale_)
        norm_ae = self._normalize_anomaly(ae_error, self.ae_threshold_, self.ae_scale_)

        w_sup = float(self.cfg["weight_supervised"])
        w_if = float(self.cfg["weight_iforest"])
        w_ae = float(self.cfg["weight_autoencoder"])

        weighted_risk = w_sup * sup_prob + w_if * norm_if + w_ae * norm_ae

        # Hybrid safeguard: if BOTH independent anomaly detectors strongly flag a flow
        # (classic zero-day signature where supervised classifier outputs low probability),
        # elevate risk so zero-day attacks are not masked by low supervised confidence.
        if_flag = iforest_score >= self.iforest_threshold_
        ae_flag = ae_error >= self.ae_threshold_
        dual_anomaly = if_flag & ae_flag
        extreme_ae = ae_error >= (self.ae_threshold_ * 2.2)

        sup_mal = sup_prob >= float(self.cfg["supervised_attack_threshold"])
        sup_susp = sup_prob >= float(self.cfg["supervised_suspicious_threshold"])

        # Effective risk score
        risk_score = weighted_risk.copy()
        risk_score = np.where(dual_anomaly, np.maximum(risk_score, 0.72), risk_score)
        risk_score = np.where(extreme_ae, np.maximum(risk_score, 0.80), risk_score)
        risk_score = np.where(sup_mal, np.maximum(risk_score, np.maximum(0.70, sup_prob * 0.92)), risk_score)
        risk_score = np.clip(risk_score, 0.0, 1.0)

        # Binary prediction (alert triggered for SUSPICIOUS or MALICIOUS)
        n = len(sup_prob)
        threat_class = np.full(n, "NORMAL", dtype=object)
        threat_source = np.full(n, "BENIGN", dtype=object)
        severity = np.full(n, "LOW", dtype=object)

        susp_thresh = float(self.cfg["risk_suspicious_threshold"])
        mal_thresh = float(self.cfg["risk_malicious_threshold"])
        crit_thresh = float(self.cfg["severity_critical_threshold"])

        is_malicious = (risk_score >= mal_thresh) | sup_mal | dual_anomaly | extreme_ae
        is_suspicious = (~is_malicious) & ((risk_score >= susp_thresh) | sup_susp | if_flag | ae_flag)

        threat_class[is_suspicious] = "SUSPICIOUS"
        threat_class[is_malicious] = "MALICIOUS"

        # Attribution helps SOC analysts distinguish known attacks from zero-day candidates
        both_known_and_anom = sup_mal & (if_flag | ae_flag)
        only_known = sup_mal & ~(if_flag | ae_flag)
        only_anom = (~sup_mal) & (if_flag | ae_flag | extreme_ae)

        threat_source[only_known] = "KNOWN_ML_CLASSIFIER"
        threat_source[both_known_and_anom] = "HYBRID_CONFIRMED"
        threat_source[only_anom & (is_malicious | is_suspicious)] = "ZERO_DAY_ANOMALY"

        # Severity levels
        severity[(threat_class == "SUSPICIOUS")] = "MEDIUM"
        severity[(threat_class == "MALICIOUS") & (risk_score < crit_thresh)] = "HIGH"
        severity[(threat_class == "MALICIOUS") & (risk_score >= crit_thresh)] = "CRITICAL"

        return {
            "risk_score": np.round(risk_score, 4),
            "iforest_norm": np.round(norm_if, 4),
            "autoencoder_norm": np.round(norm_ae, 4),
            "iforest_flag": if_flag,
            "autoencoder_flag": ae_flag,
            "threat_class": threat_class,
            "threat_source": threat_source,
            "severity": severity,
            "is_alert": (threat_class != "NORMAL").astype(int),
            "is_malicious": (threat_class == "MALICIOUS").astype(int),
        }
