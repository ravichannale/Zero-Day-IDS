"""
Automated Threat Response Module (Report Sections 1.5.8, 1.6.8, 2.8, 2.13.6, 3.3.7).

Implements safe, policy-driven automated response:
  - Whitelist safeguard to prevent disrupting critical infrastructure IPs
  - Severity-based actions:
      CRITICAL / HIGH -> Block source IP (simulated firewall rule) + high-priority alert
      MEDIUM          -> Rate-limit / monitor + security warning
      LOW / NORMAL    -> Allow & baseline log
  - Persistent audit logs via Python `logging` + JSON incident & firewall rule exports
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.feature_extraction import summarize_flow


class ThreatResponseEngine:
    """Executes policy-based automated response actions in safe dry-run or enforced mode."""

    def __init__(self, config: dict, log_path: Path) -> None:
        self.cfg = dict(config)
        self.dry_run = bool(self.cfg.get("dry_run", True))
        self.whitelist = set(self.cfg.get("whitelisted_ips", []))
        self.auto_block_severities = set(self.cfg.get("auto_block_severities", ["HIGH", "CRITICAL"]))
        self.rate_limit_severities = set(self.cfg.get("rate_limit_severities", ["MEDIUM"]))
        self.block_duration_min = int(self.cfg.get("block_duration_minutes", 60))

        self.blocked_ips: dict[str, dict] = {}
        self.rate_limited_ips: set[str] = set()
        self.events: list[dict] = []
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.logger = self._setup_logger(self.log_path)

    @staticmethod
    def _setup_logger(log_path: Path) -> logging.Logger:
        logger = logging.getLogger("zero_day_ids.response")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
        return logger

    def respond(self, flow: dict, decision: dict) -> dict:
        """Apply policy safeguards and execute/record the automated response for one flow."""
        src_ip = str(flow.get("src_ip", "unknown"))
        dst_ip = str(flow.get("dst_ip", "unknown"))
        severity = str(decision["severity"])
        threat_class = str(decision["threat_class"])
        threat_source = str(decision["threat_source"])
        risk_score = float(decision["risk_score"])
        ts = str(flow.get("timestamp", datetime.now(timezone.utc).isoformat()))

        mode = "SIMULATED_DRY_RUN" if self.dry_run else "ENFORCED"
        action = "ALLOW"
        note = "Normal baseline traffic"

        if threat_class == "NORMAL":
            return {"action": action, "mode": mode, "note": note}

        if src_ip in self.whitelist:
            action = "ALERT_ONLY_WHITELISTED"
            note = f"Safeguard prevented auto-blocking trusted IP {src_ip}; escalated for analyst review."
            self.logger.warning(
                "WHITELIST_GUARD | %s | sev=%s risk=%.3f src=%s | %s",
                threat_source, severity, risk_score, src_ip, summarize_flow(flow),
            )
        elif severity in self.auto_block_severities:
            action = "BLOCK_IP"
            expires_at = (
                datetime.now(timezone.utc) + timedelta(minutes=self.block_duration_min)
            ).isoformat()
            if src_ip not in self.blocked_ips:
                self.blocked_ips[src_ip] = {
                    "ip": src_ip,
                    "rule": f"DENY IN from {src_ip} to any (iptables -A INPUT -s {src_ip} -j DROP)",
                    "mode": mode,
                    "reason": threat_source,
                    "max_severity": severity,
                    "max_risk_score": round(risk_score, 4),
                    "first_seen": ts,
                    "expires_at": expires_at,
                    "hit_count": 1,
                }
            else:
                entry = self.blocked_ips[src_ip]
                entry["hit_count"] += 1
                entry["max_risk_score"] = round(max(entry["max_risk_score"], risk_score), 4)
                if severity == "CRITICAL":
                    entry["max_severity"] = "CRITICAL"
            note = f"Applied simulated firewall DROP rule for {src_ip} ({self.block_duration_min}m TTL)."
            self.logger.critical(
                "AUTO_BLOCK | %s | sev=%s risk=%.3f | %s",
                threat_source, severity, risk_score, summarize_flow(flow),
            )
        elif severity in self.rate_limit_severities:
            action = "RATE_LIMIT_AND_MONITOR"
            self.rate_limited_ips.add(src_ip)
            note = f"Throttled suspicious flow from {src_ip}; flagged for watchlist monitoring."
            self.logger.warning(
                "RATE_LIMIT | %s | sev=%s risk=%.3f | %s",
                threat_source, severity, risk_score, summarize_flow(flow),
            )

        event = {
            "timestamp": ts,
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "dst_port": int(flow.get("dst_port", 0)),
            "protocol_type": str(flow.get("protocol_type", "?")),
            "ground_truth": str(flow.get("label", "UNKNOWN")),
            "threat_class": threat_class,
            "threat_source": threat_source,
            "severity": severity,
            "risk_score": round(risk_score, 4),
            "action": action,
            "mode": mode,
            "note": note,
        }
        self.events.append(event)
        return event

    def export_artifacts(self, incidents_path: Path, firewall_path: Path) -> None:
        """Save structured incident events and generated firewall rules as JSON."""
        incidents_path.parent.mkdir(parents=True, exist_ok=True)
        with open(incidents_path, "w", encoding="utf-8") as f:
            json.dump(self.events, f, indent=2)

        rules = sorted(
            self.blocked_ips.values(),
            key=lambda r: (r["max_severity"] != "CRITICAL", -r["hit_count"], -r["max_risk_score"]),
        )
        with open(firewall_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "mode": "SIMULATED_DRY_RUN" if self.dry_run else "ENFORCED",
                    "total_blocked_ips": len(rules),
                    "total_rate_limited_ips": len(self.rate_limited_ips),
                    "whitelisted_ips_protected": sorted(self.whitelist),
                    "rules": rules,
                },
                f,
                indent=2,
            )

    def summary(self) -> dict:
        action_counts: dict[str, int] = {}
        severity_counts: dict[str, int] = {}
        source_counts: dict[str, int] = {}
        for ev in self.events:
            action_counts[ev["action"]] = action_counts.get(ev["action"], 0) + 1
            severity_counts[ev["severity"]] = severity_counts.get(ev["severity"], 0) + 1
            source_counts[ev["threat_source"]] = source_counts.get(ev["threat_source"], 0) + 1
        return {
            "total_alerts": len(self.events),
            "unique_blocked_ips": len(self.blocked_ips),
            "unique_rate_limited_ips": len(self.rate_limited_ips),
            "action_counts": action_counts,
            "severity_counts": severity_counts,
            "source_counts": source_counts,
        }
