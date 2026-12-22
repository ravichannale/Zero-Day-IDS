"""
Configuration for AI-Powered Zero-Day Cyberattack Detection
and Automated Threat Response System.
Matches the architecture described in the project report (BCS076 Phase 2, CMRIT).
"""

from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"

DEFAULT_DATASET_PATH = DATA_DIR / "network_flows.csv"

# Ensure directories exist
for _dir in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Reproducibility
RANDOM_STATE = 42

# Flow / Statistical features extracted for detection (Report Section 1.5.4 & 3.3.3)
CATEGORICAL_FEATURES = ["protocol_type"]
NUMERIC_FEATURES = [
    "flow_duration_ms",
    "packet_count",
    "total_bytes",
    "avg_packet_size",
    "packet_size_std",
    "packets_per_sec",
    "bytes_per_sec",
    "syn_flag_ratio",
    "ack_flag_ratio",
    "rst_flag_ratio",
    "dst_port",
    "fwd_bwd_ratio",
    "inter_arrival_mean_ms",
    "inter_arrival_std_ms",
    "unique_dst_ports_window",
    "failed_conn_ratio",
    "payload_entropy",
]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Labels used in the benchmark dataset
KNOWN_ATTACK_LABELS = ["DoS", "PortScan", "BruteForce", "WebAttack"]
ZERODAY_ATTACK_LABELS = ["ZeroDay_Exfil", "ZeroDay_C2Beacon", "ZeroDay_SlowLoris"]
BENIGN_LABEL = "BENIGN"

# Decision Engine thresholds (Report Section 1.5.7 & 3.3.6)
# Anomaly thresholds are calibrated automatically from validation benign quantiles during training
DECISION_CONFIG = {
    "supervised_attack_threshold": 0.50,
    "supervised_suspicious_threshold": 0.30,
    "iforest_quantile": 0.96,         # 96th percentile of benign validation anomaly scores
    "autoencoder_quantile": 0.96,     # 96th percentile of benign validation reconstruction MSE
    "weight_supervised": 0.45,
    "weight_iforest": 0.25,
    "weight_autoencoder": 0.30,
    "risk_suspicious_threshold": 0.45,
    "risk_malicious_threshold": 0.65,
    "severity_critical_threshold": 0.85,
}

# Automated Threat Response safeguards (Report Section 2.8 & 2.13.6)
RESPONSE_CONFIG = {
    "dry_run": True,                  # Safe simulation mode (never alters host iptables)
    "auto_block_severities": ["HIGH", "CRITICAL"],
    "rate_limit_severities": ["MEDIUM"],
    "whitelisted_ips": [
        "10.0.0.1",      # Core gateway
        "10.0.0.2",      # Primary DNS
        "10.0.0.5",      # Internal SIEM / monitoring server
        "192.168.1.1",   # Local router
        "127.0.0.1",     # Loopback
    ],
    "block_duration_minutes": 60,
}
