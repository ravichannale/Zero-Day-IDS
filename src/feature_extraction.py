"""
Feature Extraction & Validation Module (Report Section 1.5.4 & 3.3.3).

Supports:
  - Flow-level tabular datasets (CIC-IDS2017 / UNSW-NB15 style)
  - Optional conversion from raw packet summaries (when Scapy is available)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import ALL_FEATURES


def validate_and_extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate required network flow features and derive missing statistical ratios
    such as packets_per_sec, bytes_per_sec, or avg_packet_size if absent.
    """
    out = df.copy()

    # Standardize column names (handles leading/trailing whitespace seen in CIC-IDS2017 CSVs)
    out.columns = [c.strip() for c in out.columns]

    if "avg_packet_size" not in out.columns and {"total_bytes", "packet_count"}.issubset(out.columns):
        out["avg_packet_size"] = out["total_bytes"] / np.maximum(out["packet_count"], 1)

    if "packets_per_sec" not in out.columns and {"packet_count", "flow_duration_ms"}.issubset(out.columns):
        out["packets_per_sec"] = out["packet_count"] / np.maximum(out["flow_duration_ms"] / 1000.0, 1e-3)

    if "bytes_per_sec" not in out.columns and {"total_bytes", "flow_duration_ms"}.issubset(out.columns):
        out["bytes_per_sec"] = out["total_bytes"] / np.maximum(out["flow_duration_ms"] / 1000.0, 1e-3)

    missing = [col for col in ALL_FEATURES if col not in out.columns]
    if missing:
        raise ValueError(f"Dataset is missing required flow features: {missing}")

    return out


def summarize_flow(record: dict) -> str:
    """Produce a concise human-readable flow summary for alerts and logs."""
    return (
        f"{record.get('src_ip', 'unknown')} -> {record.get('dst_ip', 'unknown')}:"
        f"{record.get('dst_port', '?')} ({record.get('protocol_type', '?')}, "
        f"{record.get('packet_count', 0)} pkts, {record.get('total_bytes', 0)} B, "
        f"dur={record.get('flow_duration_ms', 0)} ms, entropy={record.get('payload_entropy', 0)})"
    )
