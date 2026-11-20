
from pathlib import Path
import urllib.request
import zipfile
import pandas as pd


class DataLoader:
    """Downloads and loads the UCI Bike Sharing dataset."""

    DATASET_URL = (
        "https://archive.ics.uci.edu/static/public/"
        "275/bike+sharing+dataset.zip"
    )

    def __init__(self, project_root=None):

        # Project root directory
        self.project_root = Path(__file__).resolve().parents[3]

        # Dataset directory (outside src)
        self.data_dir = self.project_root / "data" / "raw"

        # Dataset files
        self.day_path = self.data_dir / "day.csv"
        self.hour_path = self.data_dir / "hour.csv"

        # Dataset file paths
        self.day_path = self.data_dir / "day.csv"
        self.hour_path = self.data_dir / "hour.csv"

        # Temporary ZIP file
        self.zip_path = self.data_dir / "bike_sharing_dataset.zip"

        print(f"Project root: {self.project_root}")
        print(f"Dataset directory: {self.data_dir}")

    def download_data(self):

        # Create dataset directory
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Check missing files
        missing_files = [
            file_name
            for file_name, file_path in [
                ("day.csv", self.day_path),
                ("hour.csv", self.hour_path)
            ]
            if not file_path.exists()
        ]

        if not missing_files:
            print("Both datasets already exist.")
            return

        print("Downloading UCI Bike Sharing Dataset...")

        try:
            # Download ZIP archive
            urllib.request.urlretrieve(
                self.DATASET_URL,
                self.zip_path
            )

            # Extract required files
            with zipfile.ZipFile(self.zip_path, "r") as zip_ref:

                available_files = {
                    Path(name).name: name
                    for name in zip_ref.namelist()
                }

                for file_name in missing_files:

                    if file_name not in available_files:
                        raise FileNotFoundError(
                            f"{file_name} not found in ZIP archive."
                        )

                    # Extract directly into data/raw
                    with zip_ref.open(
                        available_files[file_name]
                    ) as source:

                        destination = self.data_dir / file_name

                        with destination.open("wb") as target:
                            target.write(source.read())

            print("Datasets downloaded successfully.")

        except Exception as e:
            raise RuntimeError(
                f"Dataset download failed: {e}"
            ) from e

        finally:
            # Remove temporary ZIP file
            if self.zip_path.exists():
                self.zip_path.unlink()

    def load_data(self):

        # Download datasets if necessary
        self.download_data()

        # Load CSV files
        day_df = pd.read_csv(self.day_path)
        hour_df = pd.read_csv(self.hour_path)

        # Required columns
        day_required_columns = [
            'dteday', 'cnt', 'season', 'yr', 'mnth',
            'holiday', 'weekday', 'workingday', 'weathersit',
            'temp', 'atemp', 'hum', 'windspeed'
        ]

        hour_required_columns = [
            'dteday', 'cnt', 'season', 'yr', 'mnth',
            'hr', 'holiday', 'weekday', 'workingday',
            'weathersit', 'temp', 'atemp', 'hum', 'windspeed'
        ]

        # Validate daily dataset
        missing_day_columns = [
            col for col in day_required_columns
            if col not in day_df.columns
        ]

        if missing_day_columns:
            raise ValueError(
                f"Missing columns in day.csv: {missing_day_columns}"
            )

        # Validate hourly dataset
        missing_hour_columns = [
            col for col in hour_required_columns
            if col not in hour_df.columns
        ]

        if missing_hour_columns:
            raise ValueError(
                f"Missing columns in hour.csv: {missing_hour_columns}"
            )

        # Remove unnecessary columns
        day_df.drop(
            columns=['instant', 'casual', 'registered'],
            errors='ignore',
            inplace=True
        )

        hour_df.drop(
            columns=['instant', 'casual', 'registered'],
            errors='ignore',
            inplace=True
        )

        # Convert dates to datetime
        day_df['dteday'] = pd.to_datetime(day_df['dteday'])
        hour_df['dteday'] = pd.to_datetime(hour_df['dteday'])

        # Put target column first
        day_df = day_df[
            ['cnt'] + [
                col for col in day_df.columns if col != 'cnt'
            ]
        ]

        hour_df = hour_df[
            ['cnt'] + [
                col for col in hour_df.columns if col != 'cnt'
            ]
        ]

        # Create backup copies
        day_backup = day_df.copy()
        hour_backup = hour_df.copy()

        print("Datasets loaded successfully.")
        print(f"Daily dataset shape: {day_df.shape}")
        print(f"Hourly dataset shape: {hour_df.shape}")

        return day_df, day_backup, hour_df, hour_backup
