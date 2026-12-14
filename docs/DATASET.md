# Dataset Preparation & Attribution

## Primary Benchmark Dataset: CIC-IDS2017

SENTINEL is built for the **CIC-IDS2017** Intrusion Detection Evaluation Dataset provided by the Canadian Institute for Cybersecurity (University of New Brunswick):

- Official Source: <https://www.unb.ca/cic/datasets/ids-2017.html>
- Recommended Files: `MachineLearningCVE.zip` (8 CSV files covering Monday through Friday benign and attack traffic).

### Manual Placement Instructions

Because CIC-IDS2017 requires accepting the dataset provider's terms and downloading multi-hundred-megabyte archives:

1. Download `MachineLearningCVE.zip` from the UNB CIC-IDS2017 page.
2. Extract the `.csv` files into `data/raw/`:
   - `Monday-WorkingHours.pcap_ISCX.csv`
   - `Tuesday-WorkingHours.pcap_ISCX.csv`
   - `Wednesday-workingHours.pcap_ISCX.csv`
   - `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`
   - `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv`
   - `Friday-WorkingHours-Morning.pcap_ISCX.csv`
   - `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`
   - `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`
3. Run dataset validation and training:
   ```bash
   python scripts/validate_dataset.py
   python scripts/train_models.py
   ```

When `data/raw/*.csv` files exist, SENTINEL automatically prioritizes them over `data/sample/`.

## Synthetic Demonstration Mode

When no real CIC-IDS2017 CSVs are present, `scripts/generate_demo_data.py` creates a small synthetic CSV (`data/sample/demo_cicids_flows.csv`) strictly for verifying the API, database, SHAP integration, and frontend dashboard.

- Every model and prediction produced from `data/sample/` is flagged with `is_synthetic_demo: true`.
- The UI displays a persistent amber banner whenever demonstration mode is active.
- Synthetic demonstration metrics must **never** be presented as real-world CIC-IDS2017 research accuracy.

## Supported Label Variants

`app/ml/constants.py` normalizes CIC-IDS2017 labels (including corrupted UTF-8 dash encodings in `Web Attack` rows) into:

- `BENIGN`
- `DoS` (`DoS Hulk`, `DoS GoldenEye`, `DoS slowloris`, `DoS Slowhttptest`, `Heartbleed`)
- `DDoS`
- `PortScan`
- `Brute Force` (`FTP-Patator`, `SSH-Patator`)
- `Botnet` (`Bot`)
- `Web Attack` (`Web Attack - Brute Force`, `XSS`, `Sql Injection`)
- `Infiltration`
