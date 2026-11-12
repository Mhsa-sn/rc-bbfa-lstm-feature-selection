
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class DataPreprocessor:

    def standard_scaler(self, data):
        df = data
        feature_names = list(df.columns.values)

        print("features; ", feature_names)

        scaler = MinMaxScaler()
        df_scaled = scaler.fit_transform(df.to_numpy())

        df_scaled = pd.DataFrame(
            df_scaled,
            columns=feature_names
        )

        return df_scaled

    def normalize_data(self, data):
        df = data

        print(df['Response'].value_counts())

        df_min_max_scaled = df.copy()

        for column in df_min_max_scaled.columns[1:]:
            df_min_max_scaled[column] = (
                (df_min_max_scaled[column] - df_min_max_scaled[column].min()) /
                (df_min_max_scaled[column].max() - df_min_max_scaled[column].min())
            )

        df_min_max_scaled['Response'] = (
            (df_min_max_scaled['Response'] - df_min_max_scaled['Response'].min()) /
            (df_min_max_scaled['Response'].max() - df_min_max_scaled['Response'].min())
        )

        return df_min_max_scaled

    def inverse_scaler(self, data, column, pred):
        df = data[[column]].copy()
        feature_names = list(df.columns.values)

        scaler = MinMaxScaler()
        df_scaled = scaler.fit_transform(df.to_numpy())

        df_scaled = pd.DataFrame(
            df_scaled,
            columns=feature_names
        )

        y_new = pd.DataFrame(pred, columns=['pred'])
        y_new_inverse = scaler.inverse_transform(y_new)

        return y_new_inverse
