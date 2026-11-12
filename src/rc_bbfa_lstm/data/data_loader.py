
import pandas as pd
import numpy as np


class DataLoader:
    """Loads and prepares the initial dataset."""

    NUMERIC_COLUMNS = [
        'CO', 'o3', 'no2', 'so2', 'pm10', 'pm25',
        'av_precipitation', 'av_min_temprature',
        'av_max_temprature', 'av_min_max_tem',
        'av_suny_hours', 'av_humidity',
        'av_max_wind_speed', 'av_max_wind_direction',
        'av_air_pressure', 'av_horizantal_sight',
        'av_abrnaki'
    ]

    def load_data(self, file_dir):
        df = pd.read_csv(file_dir)

        df.replace('#NULL!', np.nan, inplace=True)

        for col in self.NUMERIC_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        for col in self.NUMERIC_COLUMNS:
            mean_value = df[col].mean()
            df[col].fillna(value=mean_value, inplace=True)

        time = pd.to_datetime(df.pop('Date'), format='%m/%d/%Y')
        df.index = time

        backup = df.copy()

        return df, backup
