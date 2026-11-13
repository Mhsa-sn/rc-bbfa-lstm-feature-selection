
import pandas as pd
import zipfile
import urllib.request

from pathlib import Path


class DataLoader:
    """Downloads and loads the UCI Bike Sharing daily dataset."""

    DATASET_URL = (
        "https://archive.ics.uci.edu/static/public/"
        "275/bike+sharing+dataset.zip"
    )

    def __init__(self):
        # Project root directory
        self.project_root = Path(__file__).resolve().parents[3]

        # Dataset directory
        self.data_dir = self.project_root / "data" / "raw"

        # Dataset file
        self.data_path = self.data_dir / "day.csv"

    def download_data(self):
        """Download and extract the dataset if it is not available."""

        self.data_dir.mkdir(parents=True, exist_ok=True)

        zip_path = self.data_dir / "bike_sharing_dataset.zip"

        print("Downloading UCI Bike Sharing Dataset...")

        urllib.request.urlretrieve(
            self.DATASET_URL,
            zip_path
        )

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extract("day.csv", self.data_dir)

        zip_path.unlink()

        print("Dataset downloaded successfully.")

    def load_data(self):
        """Load and prepare the daily dataset."""

        if not self.data_path.exists():
            self.download_data()

        df = pd.read_csv(self.data_path)

        # Validate required columns
        required_columns = [
            'dteday', 'cnt', 'season', 'yr', 'mnth',
            'holiday', 'weekday', 'workingday', 'weathersit',
            'temp', 'atemp', 'hum', 'windspeed'
        ]

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        # Remove identifier and target-derived columns
        df.drop(
            columns=['instant', 'casual', 'registered'],
            errors='ignore',
            inplace=True
        )

        # Convert date
        df.index = pd.to_datetime(df.pop('dteday'))
        df.index.name = 'date'

        # Convert numeric columns
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # Ensure target is the first column
        feature_columns = [
            col for col in df.columns if col != 'cnt'
        ]

        df = df[['cnt'] + feature_columns]

        # Sort chronologically
        df.sort_index(inplace=True)

        backup = df.copy()

        return df, backup
