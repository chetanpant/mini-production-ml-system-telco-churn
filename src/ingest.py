
from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MASTER_PATH = PROJECT_ROOT / "data/processed/training_data.csv"
INCOMING_FOLDER = PROJECT_ROOT / "data/incoming"
LOG_PATH = PROJECT_ROOT / "artifacts/ingestion_log.txt"


def ingest_data():
    master_data = pd.read_csv(MASTER_PATH)
    incoming_files = list(INCOMING_FOLDER.glob("*.csv"))

    rows_before = len(master_data)
    rows_read = 0

    for file in incoming_files:
        new_data = pd.read_csv(file)
        rows_read += len(new_data)
        master_data = pd.concat(
            [master_data, new_data],
            ignore_index=True
        )

    master_data = master_data.drop_duplicates(
        subset="customerID",
        keep="last"
    )

    rows_added = len(master_data) - rows_before
    master_data.to_csv(MASTER_PATH, index=False)

    log_message = (
        f"{pd.Timestamp.now()} | "
        f"Rows read: {rows_read} | "
        f"Rows added: {rows_added} | "
        f"Total rows: {len(master_data)}"
    )

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(LOG_PATH, "a") as log_file:
        log_file.write(log_message + "\n")

    print(log_message)


if __name__ == "__main__":
    ingest_data()
