"""Constants, label mappings, and feature metadata for CIC-IDS2017 compatible flows."""

import re

# Identifiers and post-event / metadata columns that must never be used as model inputs
EXCLUDED_IDENTIFIER_COLUMNS: set[str] = {
    "flow_id",
    "source_ip",
    "src_ip",
    "destination_ip",
    "dst_ip",
    "source_port",
    "src_port",
    "timestamp",
    "label",
    "attack_cat",
    "is_attack",
}

TARGET_COLUMN_CANDIDATES: tuple[str, ...] = (
    "label",
    "attack_label",
    "attack_cat",
    "class",
    "target",
)

TIMESTAMP_COLUMN_CANDIDATES: tuple[str, ...] = (
    "timestamp",
    "flow_timestamp",
    "time",
    "datetime",
)

# Map raw CIC-IDS2017 label strings (lowercased, cleaned) to canonical attack categories
RAW_LABEL_TO_CATEGORY: dict[str, str] = {
    "benign": "BENIGN",
    "normal": "BENIGN",
    "dos hulk": "DoS",
    "dos goldeneye": "DoS",
    "dos slowloris": "DoS",
    "dos slowhttptest": "DoS",
    "dos": "DoS",
    "heartbleed": "DoS",
    "ddos": "DDoS",
    "portscan": "PortScan",
    "port scan": "PortScan",
    "ftp-patator": "Brute Force",
    "ssh-patator": "Brute Force",
    "brute force": "Brute Force",
    "bot": "Botnet",
    "botnet": "Botnet",
    "web attack - brute force": "Web Attack",
    "web attack brute force": "Web Attack",
    "web attack - xss": "Web Attack",
    "web attack xss": "Web Attack",
    "web attack - sql injection": "Web Attack",
    "web attack sql injection": "Web Attack",
    "web attack": "Web Attack",
    "infiltration": "Infiltration",
}

# Canonical 22 core CIC-IDS2017 network flow features used in the demonstration dataset
# and prioritized for manual flow inspection UI. Real CIC-IDS2017 CSVs with additional
# flow features are also fully supported dynamically.
CORE_FLOW_FEATURES: list[dict[str, str]] = [
    {
        "name": "destination_port",
        "label": "Destination Port",
        "description": "Target TCP/UDP port number on the destination host.",
        "unit": "port",
    },
    {
        "name": "flow_duration",
        "label": "Flow Duration",
        "description": "Total duration of the network flow in microseconds.",
        "unit": "us",
    },
    {
        "name": "total_fwd_packets",
        "label": "Total Forward Packets",
        "description": "Number of packets sent in the forward direction (source to destination).",
        "unit": "packets",
    },
    {
        "name": "total_backward_packets",
        "label": "Total Backward Packets",
        "description": "Number of packets sent in the backward direction (destination to source).",
        "unit": "packets",
    },
    {
        "name": "total_length_of_fwd_packets",
        "label": "Total Length of Fwd Packets",
        "description": "Total payload/packet bytes transmitted in the forward direction.",
        "unit": "bytes",
    },
    {
        "name": "total_length_of_bwd_packets",
        "label": "Total Length of Bwd Packets",
        "description": "Total payload/packet bytes transmitted in the backward direction.",
        "unit": "bytes",
    },
    {
        "name": "fwd_packet_length_max",
        "label": "Fwd Packet Length Max",
        "description": "Maximum size of a packet observed in the forward direction.",
        "unit": "bytes",
    },
    {
        "name": "fwd_packet_length_mean",
        "label": "Fwd Packet Length Mean",
        "description": "Mean size of packets in the forward direction.",
        "unit": "bytes",
    },
    {
        "name": "bwd_packet_length_max",
        "label": "Bwd Packet Length Max",
        "description": "Maximum size of a packet observed in the backward direction.",
        "unit": "bytes",
    },
    {
        "name": "bwd_packet_length_mean",
        "label": "Bwd Packet Length Mean",
        "description": "Mean size of packets in the backward direction.",
        "unit": "bytes",
    },
    {
        "name": "flow_bytes_s",
        "label": "Flow Bytes/s",
        "description": "Throughput rate of flow bytes transferred per second.",
        "unit": "bytes/s",
    },
    {
        "name": "flow_packets_s",
        "label": "Flow Packets/s",
        "description": "Rate of packets transferred per second across the flow.",
        "unit": "packets/s",
    },
    {
        "name": "flow_iat_mean",
        "label": "Flow IAT Mean",
        "description": "Mean inter-arrival time between consecutive packets in the flow.",
        "unit": "us",
    },
    {
        "name": "flow_iat_std",
        "label": "Flow IAT Std",
        "description": "Standard deviation of inter-arrival time between packets.",
        "unit": "us",
    },
    {
        "name": "fwd_iat_total",
        "label": "Fwd IAT Total",
        "description": "Total inter-arrival time between forward packets.",
        "unit": "us",
    },
    {
        "name": "bwd_iat_total",
        "label": "Bwd IAT Total",
        "description": "Total inter-arrival time between backward packets.",
        "unit": "us",
    },
    {
        "name": "syn_flag_count",
        "label": "SYN Flag Count",
        "description": "Count of TCP packets with the SYN flag set (connection initiation).",
        "unit": "count",
    },
    {
        "name": "rst_flag_count",
        "label": "RST Flag Count",
        "description": "Count of TCP packets with the RST flag set (connection reset).",
        "unit": "count",
    },
    {
        "name": "psh_flag_count",
        "label": "PSH Flag Count",
        "description": "Count of TCP packets with the PSH flag set (immediate push).",
        "unit": "count",
    },
    {
        "name": "ack_flag_count",
        "label": "ACK Flag Count",
        "description": "Count of TCP packets with the ACK flag set.",
        "unit": "count",
    },
    {
        "name": "init_win_bytes_forward",
        "label": "Init Win Bytes Forward",
        "description": "Initial TCP window size advertised in the forward direction.",
        "unit": "bytes",
    },
    {
        "name": "packet_length_variance",
        "label": "Packet Length Variance",
        "description": "Statistical variance of packet lengths across the entire flow.",
        "unit": "bytes^2",
    },
]

FEATURE_DESCRIPTION_MAP: dict[str, dict[str, str]] = {
    item["name"]: item for item in CORE_FLOW_FEATURES
}


def normalize_column_name(col: str) -> str:
    """Normalize raw CSV column header into clean snake_case identifier."""
    cleaned = str(col).strip().lower()
    cleaned = cleaned.replace("/", "_").replace("-", "_").replace(".", "_")
    cleaned = re.sub(r"[^a-z0-9_]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


def normalize_attack_label(raw_label: str) -> str:
    """Map raw CIC-IDS2017 label variants (including corrupted dashes) to canonical names."""
    if raw_label is None:
        return "UNKNOWN"
    text = str(raw_label).strip()
    # Handle common CIC-IDS2017 UTF-8 replacement character / en-dash artifacts in Web Attack labels
    text_clean = re.sub(r"[\ufffd\u2013\u2014?]+", " - ", text)
    text_clean = re.sub(r"\s+", " ", text_clean).strip().lower()

    if text_clean in RAW_LABEL_TO_CATEGORY:
        return RAW_LABEL_TO_CATEGORY[text_clean]

    if "benign" in text_clean or text_clean == "normal":
        return "BENIGN"
    if "ddos" in text_clean:
        return "DDoS"
    if "dos" in text_clean or "heartbleed" in text_clean:
        return "DoS"
    if "port" in text_clean and "scan" in text_clean:
        return "PortScan"
    if "patator" in text_clean or ("brute" in text_clean and "web" not in text_clean):
        return "Brute Force"
    if "bot" in text_clean:
        return "Botnet"
    if "web attack" in text_clean or "xss" in text_clean or "sql" in text_clean:
        return "Web Attack"
    if "infiltration" in text_clean:
        return "Infiltration"

    # Preserve unrecognized labels safely in title case rather than fabricating a category
    return text.strip() or "UNKNOWN"
