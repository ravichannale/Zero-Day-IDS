# Zero-Day IDS

AI-Powered Zero-Day Cyberattack Detection and Automated Threat Response System.

This project implements a machine-learning-based intrusion detection system that combines supervised classifiers with unsupervised anomaly detection to identify both known attacks and previously unseen zero-day attacks. It also demonstrates automated, policy-based threat response in safe dry-run mode.

Repository: https://github.com/ravichannale/Zero-Day-IDS

## Project Overview

The system processes network-flow records and:

- Detects benign traffic and known attack families.
- Identifies unseen zero-day attack families.
- Combines XGBoost, Isolation Forest, and a neural autoencoder.
- Assigns threat class, threat source, severity, and risk score.
- Simulates firewall blocking or rate limiting without changing the host network.
- Generates metrics, logs, JSON artifacts, reports, and evaluation plots.

The project is based on the BCS076 Project Phase 2 report from the Department of CSE, CMR Institute of Technology, Bangalore (2025-2026).

## Detection Pipeline

1. **Input**
   - Reads `data/network_flows.csv`.
   - Alternatively generates a synthetic 12,000-row benchmark dataset.
   - The input is a CSV network-flow dataset, not a video.

2. **Preprocessing**
   - Handles infinite and missing values.
   - Removes duplicate rows.
   - Imputes numerical and categorical values.
   - One-hot encodes `protocol_type`.
   - Scales numerical features with `RobustScaler`.

3. **Feature Extraction**
   - Validates and derives flow and statistical features.
   - Includes duration, packet count, bytes, packet rates, TCP flag ratios, jitter, port diversity, failed connection ratio, and payload entropy.

4. **Detection Models**
   - Random Forest
   - SVM with RBF kernel
   - XGBoost
   - Isolation Forest
   - Neural autoencoder

5. **Decision Engine**
   - Trains supervised models only on benign and known attack traffic.
   - Trains anomaly models only on benign traffic.
   - Keeps zero-day families strictly outside training and calibration.
   - Combines supervised and anomaly scores into a risk score.

6. **Automated Response**
   - Allows normal traffic.
   - Rate-limits medium-severity alerts.
   - Simulates firewall DROP rules for high/critical alerts.
   - Protects configured whitelisted IP addresses.
   - Runs in dry-run mode by default.

7. **Outputs**
   - Saves trained models.
   - Creates evaluation metrics and plots.
   - Writes alert logs and structured incident artifacts.

## Dataset

The project uses `data/network_flows.csv`.

- 12,000 network-flow records
- Synthetic CIC-IDS2017 / UNSW-NB15-style benchmark
- Not the original CIC-IDS2017 or UNSW-NB15 dataset
- Benign traffic
- Known attacks: `DoS`, `PortScan`, `BruteForce`, `WebAttack`
- Zero-day attacks: `ZeroDay_Exfil`, `ZeroDay_C2Beacon`, `ZeroDay_SlowLoris`

The dataset generator is available at `data/generate_dataset.py`.

## Project Structure

```text
Zero-Day-IDS/
├── README.md
├── requirements.txt
├── config.py
├── train.py
├── detect_realtime.py
├── data/
│   ├── generate_dataset.py
│   └── network_flows.csv
├── src/
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── models.py
│   ├── decision_engine.py
│   ├── response_engine.py
│   └── visualize.py
├── models/
│   └── Saved trained joblib models
└── outputs/
    ├── metrics.json
    ├── security_report.txt
    ├── incident_events.json
    ├── firewall_rules.json
    ├── realtime_replay.json
    └── plots/
```

## Requirements

- Windows 10/11 or another Python-capable operating system
- Python 3.10 or newer
- Internet access for installing Python packages

Python dependencies:

- NumPy
- pandas
- scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- joblib

## Installation on Windows

Open PowerShell in the project folder:

```powershell
cd C:\path\to\Zero-Day-IDS
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks the activation script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## Running the Project

### 1. Train and Evaluate

Use the existing dataset:

```powershell
python train.py
```

Regenerate the synthetic dataset and then train:

```powershell
python train.py --regenerate
```

Use a custom CSV:

```powershell
python train.py --dataset C:\path\to\dataset.csv
```

The training pipeline:

- Cleans and validates the dataset.
- Splits known traffic into training, validation, and test sets.
- Keeps zero-day records strictly in the test set.
- Trains and evaluates all models.
- Saves trained models to `models/`.
- Creates reports, metrics, logs, firewall rules, and plots in `outputs/`.

### 2. Run the Real-Time Replay Demo

```powershell
python detect_realtime.py --samples 24
```

The replay:

- Loads the saved models.
- Samples balanced benign, known-attack, and zero-day flows.
- Runs the full detection and response pipeline.
- Prints a live table to the terminal.
- Saves the complete trace to `outputs/realtime_replay.json`.

Use a custom dataset:

```powershell
python detect_realtime.py --dataset C:\path\to\dataset.csv --samples 24
```

## Latest Verified Run

The latest verified run used the existing `data/network_flows.csv`:

- Clean rows: 12,000
- Test rows: 3,600
- Benign test rows: 1,400
- Known attack test rows: 700
- Unseen zero-day test rows: 1,500
- Hybrid system accuracy: 98.00%
- Hybrid system zero-day recall: 100%
- Real-time replay: 24 flows, 16 alerts

These results can vary slightly when the dataset is regenerated or dependencies are updated.

## Generated Outputs

| File | Purpose |
|---|---|
| `outputs/metrics.json` | Model metrics, thresholds, feature importances, and summaries |
| `outputs/security_report.txt` | Human-readable evaluation report |
| `outputs/incident_events.json` | Structured incident events |
| `outputs/incident_alerts.log` | Incident audit log |
| `outputs/firewall_rules.json` | Simulated firewall rules |
| `outputs/realtime_replay.json` | Real-time replay trace |
| `outputs/plots/` | Seven evaluation and visualization charts |

## Safety

The response engine uses `dry_run = True` by default.

It does not modify real firewall or operating-system networking settings. Blocking and rate-limiting actions are recorded as simulated rules and logs.

## Zero-Day Validation Rigor

The three zero-day families are never used for:

- Supervised model training
- Anomaly model training
- Threshold calibration

They appear only in the test set. This demonstrates whether the anomaly-based portion of the hybrid system can detect attacks that supervised models have never seen.

## Team

- Ravi - 1CR23CS144
- Charan R A - 1CR23CS047
- Project guide: Mrs V N Manju
- Department of CSE, CMR Institute of Technology, Bangalore
