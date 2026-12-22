"""
Synthetic CIC-IDS2017 / UNSW-NB15-style Network Flow Dataset Generator.

Generates realistic flow-level records for:
  - BENIGN (web, DNS, SSH, backup traffic with realistic variance)
  - Known Attack Classes (used in training + test):
      DoS, PortScan, BruteForce, WebAttack
  - Unseen Zero-Day Attack Classes (HELD OUT strictly for testing):
      ZeroDay_Exfil, ZeroDay_C2Beacon, ZeroDay_SlowLoris

All records include source/destination IPs, timestamps, protocol, and 17
statistical/behavioral flow features matching the project report (Section 1.5.4).
"""

from datetime import datetime, timedelta
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DEFAULT_DATASET_PATH, RANDOM_STATE


def _clip_positive(arr: np.ndarray, low: float = 1e-3, high: float | None = None) -> np.ndarray:
    return np.clip(arr, low, high) if high is not None else np.maximum(arr, low)


def _sample_ips(rng: np.random.Generator, n: int, pool: list[str]) -> list[str]:
    return rng.choice(pool, size=n, replace=True).tolist()


def _make_benign(rng: np.random.Generator, n: int) -> pd.DataFrame:
    # Mix of web (60%), DNS (20%), SSH/internal (12%), file transfer/backup (8%)
    profiles = rng.choice(["web", "dns", "ssh", "backup"], size=n, p=[0.60, 0.20, 0.12, 0.08])

    protocol = np.empty(n, dtype=object)
    dst_port = np.zeros(n, dtype=int)
    duration = np.zeros(n)
    pkt_count = np.zeros(n)
    avg_pkt = np.zeros(n)
    pkt_std = np.zeros(n)
    syn_r = np.zeros(n)
    ack_r = np.zeros(n)
    rst_r = np.zeros(n)
    fwd_bwd = np.zeros(n)
    iat_mean = np.zeros(n)
    iat_std = np.zeros(n)
    uniq_ports = np.zeros(n)
    fail_r = np.zeros(n)
    entropy = np.zeros(n)

    for i, prof in enumerate(profiles):
        if prof == "web":
            protocol[i] = "TCP"
            dst_port[i] = int(rng.choice([80, 443, 8080, 8443], p=[0.25, 0.65, 0.05, 0.05]))
            duration[i] = rng.lognormal(mean=6.8, sigma=1.1)
            pkt_count[i] = rng.lognormal(mean=3.0, sigma=0.7)
            avg_pkt[i] = rng.normal(540, 180)
            pkt_std[i] = rng.normal(190, 70)
            syn_r[i] = rng.beta(1.5, 18)
            ack_r[i] = rng.beta(14, 3)
            rst_r[i] = rng.beta(0.6, 40)
            fwd_bwd[i] = rng.lognormal(mean=-0.3, sigma=0.5)
            iat_mean[i] = rng.lognormal(mean=4.2, sigma=0.8)
            iat_std[i] = iat_mean[i] * rng.uniform(0.45, 1.35)
            uniq_ports[i] = rng.integers(1, 5)
            fail_r[i] = rng.beta(0.6, 35)
            entropy[i] = rng.normal(5.4, 0.7)
        elif prof == "dns":
            protocol[i] = "UDP"
            dst_port[i] = 53
            duration[i] = rng.lognormal(mean=3.4, sigma=0.7)
            pkt_count[i] = rng.integers(2, 8)
            avg_pkt[i] = rng.normal(115, 35)
            pkt_std[i] = rng.normal(28, 12)
            syn_r[i] = 0.0
            ack_r[i] = 0.0
            rst_r[i] = 0.0
            fwd_bwd[i] = rng.normal(0.95, 0.25)
            iat_mean[i] = rng.lognormal(mean=2.8, sigma=0.6)
            iat_std[i] = iat_mean[i] * rng.uniform(0.3, 1.1)
            uniq_ports[i] = rng.integers(1, 3)
            fail_r[i] = rng.beta(0.5, 45)
            entropy[i] = rng.normal(4.6, 0.5)
        elif prof == "ssh":
            protocol[i] = "TCP"
            dst_port[i] = 22
            duration[i] = rng.lognormal(mean=8.2, sigma=0.9)
            pkt_count[i] = rng.lognormal(mean=3.5, sigma=0.6)
            avg_pkt[i] = rng.normal(210, 65)
            pkt_std[i] = rng.normal(85, 30)
            syn_r[i] = rng.beta(1.2, 22)
            ack_r[i] = rng.beta(16, 2)
            rst_r[i] = rng.beta(0.5, 45)
            fwd_bwd[i] = rng.normal(0.85, 0.25)
            iat_mean[i] = rng.lognormal(mean=5.1, sigma=0.7)
            iat_std[i] = iat_mean[i] * rng.uniform(0.5, 1.4)
            uniq_ports[i] = rng.integers(1, 3)
            fail_r[i] = rng.beta(0.8, 30)
            entropy[i] = rng.normal(6.1, 0.45)
        else:  # backup / occasional heavy legitimate transfer
            protocol[i] = "TCP"
            dst_port[i] = int(rng.choice([443, 445, 22]))
            duration[i] = rng.lognormal(mean=9.0, sigma=0.7)
            pkt_count[i] = rng.lognormal(mean=4.9, sigma=0.55)
            avg_pkt[i] = rng.normal(1150, 180)
            pkt_std[i] = rng.normal(260, 75)
            syn_r[i] = rng.beta(1.0, 30)
            ack_r[i] = rng.beta(18, 2)
            rst_r[i] = rng.beta(0.5, 50)
            fwd_bwd[i] = rng.lognormal(mean=0.8, sigma=0.45)
            iat_mean[i] = rng.lognormal(mean=3.5, sigma=0.6)
            iat_std[i] = iat_mean[i] * rng.uniform(0.4, 1.1)
            uniq_ports[i] = rng.integers(1, 4)
            fail_r[i] = rng.beta(0.5, 45)
            entropy[i] = rng.normal(6.3, 0.5)

    internal_ips = [f"192.168.1.{i}" for i in range(10, 90)] + ["10.0.0.5", "10.0.0.2"]
    server_ips = [f"10.0.0.{i}" for i in [10, 11, 12, 20, 21, 30]] + ["172.16.0.15", "172.16.0.22"]
    return _assemble_df(
        rng, n, "BENIGN", _sample_ips(rng, n, internal_ips), _sample_ips(rng, n, server_ips),
        protocol, dst_port, duration, pkt_count, avg_pkt, pkt_std, syn_r, ack_r, rst_r,
        fwd_bwd, iat_mean, iat_std, uniq_ports, fail_r, entropy,
    )


def _make_dos(rng: np.random.Generator, n: int) -> pd.DataFrame:
    protocol = rng.choice(["TCP", "UDP", "ICMP"], size=n, p=[0.65, 0.25, 0.10])
    dst_port = rng.choice([80, 443, 53, 8080], size=n, p=[0.45, 0.30, 0.15, 0.10])
    duration = rng.lognormal(mean=5.8, sigma=0.8, size=n)
    pkt_count = rng.lognormal(mean=6.8, sigma=0.65, size=n)
    avg_pkt = rng.normal(82, 28, size=n)
    pkt_std = rng.normal(18, 9, size=n)
    syn_r = np.where(protocol == "TCP", rng.beta(14, 3, size=n), 0.0)
    ack_r = np.where(protocol == "TCP", rng.beta(2, 10, size=n), 0.0)
    rst_r = np.where(protocol == "TCP", rng.beta(2, 15, size=n), 0.0)
    fwd_bwd = rng.lognormal(mean=2.4, sigma=0.5, size=n)
    iat_mean = rng.lognormal(mean=0.2, sigma=0.6, size=n)
    iat_std = iat_mean * rng.uniform(0.2, 0.8, size=n)
    uniq_ports = rng.integers(1, 4, size=n)
    fail_r = rng.beta(6, 4, size=n)
    entropy = rng.normal(2.9, 0.7, size=n)
    src_pool = [f"185.220.101.{i}" for i in range(10, 35)] + [f"203.0.113.{i}" for i in range(5, 25)]
    dst_pool = ["10.0.0.10", "10.0.0.11", "10.0.0.20"]
    return _assemble_df(
        rng, n, "DoS", _sample_ips(rng, n, src_pool), _sample_ips(rng, n, dst_pool),
        protocol, dst_port, duration, pkt_count, avg_pkt, pkt_std, syn_r, ack_r, rst_r,
        fwd_bwd, iat_mean, iat_std, uniq_ports, fail_r, entropy,
    )


def _make_portscan(rng: np.random.Generator, n: int) -> pd.DataFrame:
    protocol = rng.choice(["TCP", "UDP"], size=n, p=[0.85, 0.15])
    dst_port = rng.integers(1, 65535, size=n)
    duration = rng.lognormal(mean=4.2, sigma=0.9, size=n)
    pkt_count = rng.lognormal(mean=4.1, sigma=0.7, size=n)
    avg_pkt = rng.normal(58, 16, size=n)
    pkt_std = rng.normal(12, 6, size=n)
    syn_r = np.where(protocol == "TCP", rng.beta(12, 4, size=n), 0.0)
    ack_r = np.where(protocol == "TCP", rng.beta(1.5, 14, size=n), 0.0)
    rst_r = np.where(protocol == "TCP", rng.beta(8, 5, size=n), 0.0)
    fwd_bwd = rng.lognormal(mean=1.4, sigma=0.4, size=n)
    iat_mean = rng.lognormal(mean=1.5, sigma=0.7, size=n)
    iat_std = iat_mean * rng.uniform(0.3, 0.9, size=n)
    uniq_ports = rng.integers(25, 220, size=n)
    fail_r = rng.beta(11, 2.5, size=n)
    entropy = rng.normal(2.2, 0.5, size=n)
    src_pool = [f"198.51.100.{i}" for i in range(20, 40)] + ["192.168.1.99"]
    dst_pool = [f"10.0.0.{i}" for i in [10, 11, 12, 20, 21, 30]]
    return _assemble_df(
        rng, n, "PortScan", _sample_ips(rng, n, src_pool), _sample_ips(rng, n, dst_pool),
        protocol, dst_port, duration, pkt_count, avg_pkt, pkt_std, syn_r, ack_r, rst_r,
        fwd_bwd, iat_mean, iat_std, uniq_ports, fail_r, entropy,
    )


def _make_bruteforce(rng: np.random.Generator, n: int) -> pd.DataFrame:
    protocol = np.array(["TCP"] * n, dtype=object)
    dst_port = rng.choice([22, 21, 3389, 443], size=n, p=[0.45, 0.15, 0.25, 0.15])
    duration = rng.lognormal(mean=7.3, sigma=0.7, size=n)
    pkt_count = rng.lognormal(mean=4.2, sigma=0.5, size=n)
    avg_pkt = rng.normal(175, 45, size=n)
    pkt_std = rng.normal(62, 20, size=n)
    syn_r = rng.beta(4, 9, size=n)
    ack_r = rng.beta(10, 4, size=n)
    rst_r = rng.beta(5, 7, size=n)
    fwd_bwd = rng.normal(1.6, 0.4, size=n)
    iat_mean = rng.lognormal(mean=3.3, sigma=0.55, size=n)
    iat_std = iat_mean * rng.uniform(0.25, 0.65, size=n)
    uniq_ports = rng.integers(1, 5, size=n)
    fail_r = rng.beta(13, 2, size=n)
    entropy = rng.normal(5.5, 0.5, size=n)
    src_pool = [f"45.155.205.{i}" for i in range(10, 28)]
    dst_pool = ["10.0.0.10", "10.0.0.21", "10.0.0.30"]
    return _assemble_df(
        rng, n, "BruteForce", _sample_ips(rng, n, src_pool), _sample_ips(rng, n, dst_pool),
        protocol, dst_port, duration, pkt_count, avg_pkt, pkt_std, syn_r, ack_r, rst_r,
        fwd_bwd, iat_mean, iat_std, uniq_ports, fail_r, entropy,
    )


def _make_webattack(rng: np.random.Generator, n: int) -> pd.DataFrame:
    protocol = np.array(["TCP"] * n, dtype=object)
    dst_port = rng.choice([80, 443, 8080, 8443], size=n, p=[0.35, 0.40, 0.15, 0.10])
    duration = rng.lognormal(mean=6.5, sigma=0.8, size=n)
    pkt_count = rng.lognormal(mean=3.7, sigma=0.6, size=n)
    avg_pkt = rng.normal(760, 170, size=n)
    pkt_std = rng.normal(310, 80, size=n)
    syn_r = rng.beta(2.5, 12, size=n)
    ack_r = rng.beta(12, 3, size=n)
    rst_r = rng.beta(2.0, 14, size=n)
    fwd_bwd = rng.lognormal(mean=1.25, sigma=0.45, size=n)
    iat_mean = rng.lognormal(mean=3.7, sigma=0.65, size=n)
    iat_std = iat_mean * rng.uniform(0.35, 1.0, size=n)
    uniq_ports = rng.integers(1, 6, size=n)
    fail_r = rng.beta(4.5, 6, size=n)
    entropy = rng.normal(6.95, 0.45, size=n)
    src_pool = [f"91.240.118.{i}" for i in range(10, 26)]
    dst_pool = ["10.0.0.10", "10.0.0.11", "10.0.0.12"]
    return _assemble_df(
        rng, n, "WebAttack", _sample_ips(rng, n, src_pool), _sample_ips(rng, n, dst_pool),
        protocol, dst_port, duration, pkt_count, avg_pkt, pkt_std, syn_r, ack_r, rst_r,
        fwd_bwd, iat_mean, iat_std, uniq_ports, fail_r, entropy,
    )


# --- HELD-OUT ZERO-DAY ATTACK FAMILIES (Never seen during training!) ---

def _make_zeroday_exfil(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Stealthy encrypted/DNS-tunneled data exfiltration (low rate, high entropy, extreme outbound ratio)."""
    protocol = rng.choice(["UDP", "TCP"], size=n, p=[0.45, 0.55])
    dst_port = rng.choice([53, 443, 8443, 4444], size=n, p=[0.40, 0.30, 0.15, 0.15])
    duration = rng.lognormal(mean=10.3, sigma=0.55, size=n)
    pkt_count = rng.lognormal(mean=5.3, sigma=0.45, size=n)
    avg_pkt = rng.normal(980, 140, size=n)
    pkt_std = rng.normal(410, 65, size=n)
    syn_r = np.where(protocol == "TCP", rng.beta(1.0, 25, size=n), 0.0)
    ack_r = np.where(protocol == "TCP", rng.beta(14, 2, size=n), 0.0)
    rst_r = np.where(protocol == "TCP", rng.beta(0.5, 45, size=n), 0.0)
    fwd_bwd = rng.lognormal(mean=3.3, sigma=0.45, size=n)  # Huge outbound skew
    iat_mean = rng.lognormal(mean=5.4, sigma=0.45, size=n)
    iat_std = iat_mean * rng.uniform(0.08, 0.25, size=n)
    uniq_ports = rng.integers(1, 3, size=n)
    fail_r = rng.beta(0.5, 45, size=n)
    entropy = rng.normal(7.78, 0.18, size=n)  # Near-max random encrypted entropy
    src_pool = ["192.168.1.42", "192.168.1.57", "192.168.1.73"]
    dst_pool = ["194.26.135.88", "77.83.39.14", "185.193.88.21"]
    return _assemble_df(
        rng, n, "ZeroDay_Exfil", _sample_ips(rng, n, src_pool), _sample_ips(rng, n, dst_pool),
        protocol, dst_port, duration, pkt_count, avg_pkt, pkt_std, syn_r, ack_r, rst_r,
        fwd_bwd, iat_mean, iat_std, uniq_ports, fail_r, entropy,
    )


def _make_zeroday_c2(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Covert Command-and-Control beaconing (ultra-periodic low jitter, weird ports, high entropy small payload)."""
    protocol = rng.choice(["TCP", "UDP"], size=n, p=[0.75, 0.25])
    dst_port = rng.choice([4444, 9001, 1337, 6667, 50050], size=n)
    duration = rng.lognormal(mean=10.6, sigma=0.45, size=n)
    pkt_count = rng.lognormal(mean=3.8, sigma=0.35, size=n)
    avg_pkt = rng.normal(148, 22, size=n)
    pkt_std = rng.normal(6, 3, size=n)                     # Uniform beacon size
    syn_r = np.where(protocol == "TCP", rng.beta(1.5, 18, size=n), 0.0)
    ack_r = np.where(protocol == "TCP", rng.beta(14, 3, size=n), 0.0)
    rst_r = np.where(protocol == "TCP", rng.beta(0.6, 40, size=n), 0.0)
    fwd_bwd = rng.normal(1.02, 0.12, size=n)
    iat_mean = rng.lognormal(mean=6.9, sigma=0.35, size=n)
    iat_std = iat_mean * rng.uniform(0.01, 0.05, size=n)   # Robotic periodicity
    uniq_ports = rng.integers(1, 2, size=n)
    fail_r = rng.beta(0.5, 40, size=n)
    entropy = rng.normal(7.55, 0.22, size=n)
    src_pool = ["192.168.1.33", "192.168.1.64", "192.168.1.81"]
    dst_pool = ["45.142.212.19", "185.234.217.52", "91.214.124.7"]
    return _assemble_df(
        rng, n, "ZeroDay_C2Beacon", _sample_ips(rng, n, src_pool), _sample_ips(rng, n, dst_pool),
        protocol, dst_port, duration, pkt_count, avg_pkt, pkt_std, syn_r, ack_r, rst_r,
        fwd_bwd, iat_mean, iat_std, uniq_ports, fail_r, entropy,
    )


def _make_zeroday_slowloris(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Novel low-rate exhaustion attack (extreme duration, tiny packets, near-zero throughput)."""
    protocol = np.array(["TCP"] * n, dtype=object)
    dst_port = rng.choice([80, 443, 8080], size=n, p=[0.45, 0.40, 0.15])
    duration = rng.lognormal(mean=11.4, sigma=0.45, size=n)  # Very long-lived connections
    pkt_count = rng.lognormal(mean=2.5, sigma=0.35, size=n)
    avg_pkt = rng.normal(46, 10, size=n)
    pkt_std = rng.normal(4, 2, size=n)
    syn_r = rng.beta(1.5, 16, size=n)
    ack_r = rng.beta(13, 3, size=n)
    rst_r = rng.beta(0.5, 40, size=n)
    fwd_bwd = rng.lognormal(mean=2.6, sigma=0.4, size=n)
    iat_mean = rng.lognormal(mean=8.8, sigma=0.4, size=n)
    iat_std = iat_mean * rng.uniform(0.02, 0.09, size=n)
    uniq_ports = rng.integers(1, 2, size=n)
    fail_r = rng.beta(2.5, 9, size=n)
    entropy = rng.normal(3.3, 0.4, size=n)
    src_pool = ["176.113.115.44", "185.156.73.9", "193.32.162.17"]
    dst_pool = ["10.0.0.10", "10.0.0.11"]
    return _assemble_df(
        rng, n, "ZeroDay_SlowLoris", _sample_ips(rng, n, src_pool), _sample_ips(rng, n, dst_pool),
        protocol, dst_port, duration, pkt_count, avg_pkt, pkt_std, syn_r, ack_r, rst_r,
        fwd_bwd, iat_mean, iat_std, uniq_ports, fail_r, entropy,
    )


def _assemble_df(
    rng, n, label, src_ips, dst_ips, protocol, dst_port, duration, pkt_count,
    avg_pkt, pkt_std, syn_r, ack_r, rst_r, fwd_bwd, iat_mean, iat_std,
    uniq_ports, fail_r, entropy,
) -> pd.DataFrame:
    duration = _clip_positive(duration, 1.0, 500_000.0)
    pkt_count = np.round(_clip_positive(pkt_count, 2.0, 20_000.0)).astype(int)
    avg_pkt = _clip_positive(avg_pkt, 40.0, 1500.0)
    pkt_std = _clip_positive(pkt_std, 0.5, 700.0)
    total_bytes = np.round(pkt_count * avg_pkt).astype(int)
    duration_sec = duration / 1000.0
    packets_per_sec = pkt_count / duration_sec
    bytes_per_sec = total_bytes / duration_sec

    syn_r = np.clip(syn_r, 0.0, 1.0)
    ack_r = np.clip(ack_r, 0.0, 1.0)
    rst_r = np.clip(rst_r, 0.0, 1.0)
    fwd_bwd = _clip_positive(fwd_bwd, 0.05, 80.0)
    iat_mean = _clip_positive(iat_mean, 0.05, 20_000.0)
    iat_std = _clip_positive(iat_std, 0.01, 20_000.0)
    uniq_ports = np.clip(np.round(uniq_ports).astype(int), 1, 500)
    fail_r = np.clip(fail_r, 0.0, 1.0)
    entropy = np.clip(entropy, 0.5, 8.0)

    is_zeroday = 1 if label.startswith("ZeroDay_") else 0
    is_attack = 0 if label == "BENIGN" else 1

    return pd.DataFrame({
        "src_ip": src_ips,
        "dst_ip": dst_ips,
        "protocol_type": protocol,
        "dst_port": dst_port,
        "flow_duration_ms": np.round(duration, 2),
        "packet_count": pkt_count,
        "total_bytes": total_bytes,
        "avg_packet_size": np.round(avg_pkt, 2),
        "packet_size_std": np.round(pkt_std, 2),
        "packets_per_sec": np.round(packets_per_sec, 3),
        "bytes_per_sec": np.round(bytes_per_sec, 2),
        "syn_flag_ratio": np.round(syn_r, 4),
        "ack_flag_ratio": np.round(ack_r, 4),
        "rst_flag_ratio": np.round(rst_r, 4),
        "fwd_bwd_ratio": np.round(fwd_bwd, 4),
        "inter_arrival_mean_ms": np.round(iat_mean, 3),
        "inter_arrival_std_ms": np.round(iat_std, 3),
        "unique_dst_ports_window": uniq_ports,
        "failed_conn_ratio": np.round(fail_r, 4),
        "payload_entropy": np.round(entropy, 4),
        "label": label,
        "is_attack": is_attack,
        "is_zeroday": is_zeroday,
    })


def generate_dataset(output_path: Path = DEFAULT_DATASET_PATH, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    frames = [
        _make_benign(rng, 7000),
        _make_dos(rng, 1000),
        _make_portscan(rng, 900),
        _make_bruteforce(rng, 800),
        _make_webattack(rng, 800),
        # Strictly held-out zero-day attack families
        _make_zeroday_exfil(rng, 550),
        _make_zeroday_c2(rng, 500),
        _make_zeroday_slowloris(rng, 450),
    ]
    df = pd.concat(frames, ignore_index=True)

    # Shuffle and assign realistic sequential timestamps
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    start_time = datetime(2026, 12, 21, 9, 0, 0)
    offsets = np.cumsum(rng.uniform(0.05, 0.8, size=len(df)))
    df.insert(0, "timestamp", [(start_time + timedelta(seconds=float(s))).isoformat() for s in offsets])

    # Inject a tiny realistic amount (~0.5%) of missing values to exercise preprocessing
    miss_idx = rng.choice(df.index, size=max(1, int(0.005 * len(df))), replace=False)
    df.loc[miss_idx[: len(miss_idx) // 2], "packet_size_std"] = np.nan
    df.loc[miss_idx[len(miss_idx) // 2 :], "payload_entropy"] = np.nan

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    data = generate_dataset()
    print(f"Generated dataset: {DEFAULT_DATASET_PATH} ({len(data)} rows, {len(data.columns)} columns)")
    print(data["label"].value_counts().to_string())
