"""
Generate a clearly labeled SYNTHETIC DEMONSTRATION dataset for testing SENTINEL's
API, database, UI, and ML pipeline mechanics when real CIC-IDS2017 CSVs are absent.

IMPORTANT: This data is synthetic and MUST NOT be used to report real-world intrusion
detection research performance.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def generate_synthetic_demo_dataset(
    output_path: Path,
    n_rows: int = 2400,
    seed: int = 42,
) -> Path:
    """Create a deterministic synthetic network flow CSV matching the core CIC-IDS2017 schema."""
    rng = np.random.default_rng(seed)

    # Realistic imbalanced class proportions for demonstration
    class_specs = [
        ("BENIGN", 0.55),
        ("DoS Hulk", 0.14),
        ("DDoS", 0.11),
        ("PortScan", 0.08),
        ("SSH-Patator", 0.05),
        ("Bot", 0.04),
        ("Web Attack - XSS", 0.03),
    ]

    rows: list[dict[str, float | str]] = []
    base_time = datetime(2026, 12, 1, 8, 0, 0, tzinfo=UTC)

    for label, ratio in class_specs:
        count = max(12, round(n_rows * ratio))
        for i in range(count):
            ts = (base_time + timedelta(minutes=int(rng.integers(0, 720)))).isoformat()
            if label == "BENIGN":
                dest_port = float(rng.choice([80, 443, 53, 8080, 22]))
                duration = float(rng.lognormal(mean=9.5, sigma=1.1))
                fwd_pkts = float(rng.integers(4, 24))
                bwd_pkts = float(rng.integers(3, 22))
                fwd_len = float(fwd_pkts * rng.uniform(60, 220))
                bwd_len = float(bwd_pkts * rng.uniform(120, 650))
                fwd_max = float(rng.uniform(180, 900))
                bwd_max = float(rng.uniform(350, 1460))
                syn = float(rng.choice([0, 1], p=[0.4, 0.6]))
                rst = float(rng.choice([0, 1], p=[0.9, 0.1]))
                psh = float(rng.integers(1, 6))
                ack = float(rng.integers(2, 18))
                init_win = float(rng.choice([8192, 29200, 65535]))
            elif label == "DoS Hulk":
                dest_port = float(rng.choice([80, 443]))
                duration = float(rng.lognormal(mean=11.4, sigma=0.7))
                fwd_pkts = float(rng.integers(12, 65))
                bwd_pkts = float(rng.integers(1, 8))
                fwd_len = float(fwd_pkts * rng.uniform(280, 750))
                bwd_len = float(bwd_pkts * rng.uniform(40, 200))
                fwd_max = float(rng.uniform(600, 1460))
                bwd_max = float(rng.uniform(60, 400))
                syn = float(rng.integers(1, 4))
                rst = float(rng.integers(0, 3))
                psh = float(rng.integers(4, 15))
                ack = float(rng.integers(5, 30))
                init_win = float(rng.choice([29200, 65535]))
            elif label == "DDoS":
                dest_port = float(rng.choice([80, 443, 53]))
                duration = float(rng.lognormal(mean=8.2, sigma=0.6))
                fwd_pkts = float(rng.integers(35, 180))
                bwd_pkts = float(rng.integers(0, 4))
                fwd_len = float(fwd_pkts * rng.uniform(40, 140))
                bwd_len = float(bwd_pkts * rng.uniform(0, 80))
                fwd_max = float(rng.uniform(64, 256))
                bwd_max = float(rng.uniform(0, 120))
                syn = float(rng.integers(3, 18))
                rst = float(rng.integers(0, 2))
                psh = float(rng.integers(0, 4))
                ack = float(rng.integers(0, 6))
                init_win = float(rng.choice([512, 1024, 4096]))
            elif label == "PortScan":
                dest_port = float(rng.integers(1, 65000))
                duration = float(rng.uniform(30, 1800))
                fwd_pkts = float(rng.integers(1, 3))
                bwd_pkts = float(rng.integers(0, 2))
                fwd_len = float(fwd_pkts * rng.uniform(40, 64))
                bwd_len = float(bwd_pkts * rng.uniform(0, 60))
                fwd_max = float(rng.uniform(40, 64))
                bwd_max = float(rng.uniform(0, 60))
                syn = 1.0
                rst = float(rng.choice([1, 2], p=[0.7, 0.3]))
                psh = 0.0
                ack = float(rng.choice([0, 1]))
                init_win = float(rng.choice([1024, 2048]))
            elif label == "SSH-Patator":
                dest_port = 22.0
                duration = float(rng.lognormal(mean=10.2, sigma=0.5))
                fwd_pkts = float(rng.integers(18, 42))
                bwd_pkts = float(rng.integers(15, 38))
                fwd_len = float(fwd_pkts * rng.uniform(90, 180))
                bwd_len = float(bwd_pkts * rng.uniform(110, 240))
                fwd_max = float(rng.uniform(220, 640))
                bwd_max = float(rng.uniform(300, 760))
                syn = 1.0
                rst = float(rng.choice([0, 1], p=[0.5, 0.5]))
                psh = float(rng.integers(6, 16))
                ack = float(rng.integers(10, 30))
                init_win = 29200.0
            elif label == "Bot":
                dest_port = float(rng.choice([8080, 443, 6667]))
                duration = float(rng.lognormal(mean=11.0, sigma=0.8))
                fwd_pkts = float(rng.integers(5, 14))
                bwd_pkts = float(rng.integers(4, 12))
                fwd_len = float(fwd_pkts * rng.uniform(55, 130))
                bwd_len = float(bwd_pkts * rng.uniform(65, 150))
                fwd_max = float(rng.uniform(110, 260))
                bwd_max = float(rng.uniform(120, 300))
                syn = 1.0
                rst = 0.0
                psh = float(rng.integers(2, 6))
                ack = float(rng.integers(4, 12))
                init_win = 8192.0
            else:  # Web Attack - XSS
                dest_port = float(rng.choice([80, 443, 8080]))
                duration = float(rng.lognormal(mean=10.6, sigma=0.6))
                fwd_pkts = float(rng.integers(8, 22))
                bwd_pkts = float(rng.integers(6, 18))
                fwd_len = float(fwd_pkts * rng.uniform(220, 520))
                bwd_len = float(bwd_pkts * rng.uniform(180, 480))
                fwd_max = float(rng.uniform(500, 1300))
                bwd_max = float(rng.uniform(400, 1200))
                syn = 1.0
                rst = 0.0
                psh = float(rng.integers(4, 10))
                ack = float(rng.integers(6, 20))
                init_win = 65535.0

            sec = max(duration / 1_000_000.0, 1e-4)
            total_pkts = fwd_pkts + bwd_pkts
            total_bytes = fwd_len + bwd_len
            iat_mean = duration / max(total_pkts - 1.0, 1.0)
            iat_std = iat_mean * float(rng.uniform(0.2, 0.95))
            pkt_var = float(np.square(max(fwd_max, bwd_max) - (total_bytes / max(total_pkts, 1.0))) * 0.25)

            rows.append(
                {
                    "Timestamp": ts,
                    "Destination Port": round(dest_port, 2),
                    "Flow Duration": round(duration, 2),
                    "Total Fwd Packets": round(fwd_pkts, 2),
                    "Total Backward Packets": round(bwd_pkts, 2),
                    "Total Length of Fwd Packets": round(fwd_len, 2),
                    "Total Length of Bwd Packets": round(bwd_len, 2),
                    "Fwd Packet Length Max": round(fwd_max, 2),
                    "Fwd Packet Length Mean": round(fwd_len / max(fwd_pkts, 1.0), 4),
                    "Bwd Packet Length Max": round(bwd_max, 2),
                    "Bwd Packet Length Mean": round(bwd_len / max(bwd_pkts, 1.0), 4),
                    "Flow Bytes/s": round(total_bytes / sec, 4),
                    "Flow Packets/s": round(total_pkts / sec, 4),
                    "Flow IAT Mean": round(iat_mean, 4),
                    "Flow IAT Std": round(iat_std, 4),
                    "Fwd IAT Total": round(duration * float(rng.uniform(0.55, 0.95)), 2),
                    "Bwd IAT Total": round(duration * float(rng.uniform(0.25, 0.85)), 2),
                    "SYN Flag Count": round(syn, 2),
                    "RST Flag Count": round(rst, 2),
                    "PSH Flag Count": round(psh, 2),
                    "ACK Flag Count": round(ack, 2),
                    "Init Win Bytes Forward": round(init_win, 2),
                    "Packet Length Variance": round(pkt_var, 4),
                    "Label": label,
                }
            )

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SENTINEL synthetic demonstration dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "demo_cicids_flows.csv",
        help="Output CSV path",
    )
    parser.add_argument("--rows", type=int, default=2400, help="Approximate total rows to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    out = generate_synthetic_demo_dataset(args.output, n_rows=args.rows, seed=args.seed)
    print(f"[SYNTHETIC DEMO] Generated demonstration dataset at: {out}")


if __name__ == "__main__":
    main()
