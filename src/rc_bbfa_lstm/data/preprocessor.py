from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import numpy as np

class DataPreprocessor:

    def check_nan(self, data):
        for col in data.columns:
            nan_rows = data.index[data[col].isna()].tolist()
            nan_count = data.isnull().sum()
            if nan_rows:
                print(f"Feature: {col}")
                print(f"Number of NaN: {len(nan_rows)}")
                print(f"Row indexes : {nan_rows}")
                print("-" * 40)
        if nan_count.sum() == 0:
            print("This dataframe does not contain any NaN values.")
        else:
            #current dataset doesn't have any empty value, if any action needed, Add codes here:
            #do steps related to handle each empty value type
            print(nan_count[nan_count > 0])
            return nan_rows

        return data

    def check_duplicates(self, data):
        duplicate_count = data.duplicated().sum()

        if duplicate_count > 0:
            print(f"Number of duplicate rows: {duplicate_count}")

            data = data.drop_duplicates()

            print("Duplicate rows have been removed.")
        else:
            print("No duplicate rows found.")

        return data

    def check_data(self, data):
        df= self.check_nan(data)
        df = self.check_duplicates(df)

        return df

    #List and check value range of features
    def check_range(self, df):
        result = pd.DataFrame({
            'Min': df.min(numeric_only=True),
            'Max': df.max(numeric_only=True)
        })

        result['Range'] = result['Max'] - result['Min']

        return result

    def check_dtypes(self, df):
        for col in df.columns:
            print(f"Feature: {col} --> Data Type: {df[col].dtype}")

    def cyclical_encoding(self, df):
      # Season: 1 to 4
      df['season_sin'] = np.sin(2 * np.pi * (df['season'] - 1) / 4)
      df['season_cos'] = np.cos(2 * np.pi * (df['season'] - 1) / 4)

      # Month: 1 to 12
      df['mnth_sin'] = np.sin(2 * np.pi * (df['mnth'] - 1) / 12)
      df['mnth_cos'] = np.cos(2 * np.pi * (df['mnth'] - 1) / 12)

      # Weekday: 0 to 6
      df['weekday_sin'] = np.sin(2 * np.pi * df['weekday'] / 7)
      df['weekday_cos'] = np.cos(2 * np.pi * df['weekday'] / 7)

      # Remove original columns
      df.drop(
          columns=['season', 'mnth', 'weekday'],
          inplace=True
      )

      return df

    def one_hot_encoding(self, train_df, val_df, test_df, features):

      for feature in features:
          train_df = pd.get_dummies(
              train_df,
              columns=[feature],
              prefix=feature,
              dtype=int
          )

          val_df = pd.get_dummies(
              val_df,
              columns=[feature],
              prefix=feature,
              dtype=int
          )

          test_df = pd.get_dummies(
              test_df,
              columns=[feature],
              prefix=feature,
              dtype=int
          )

      # Ensure identical columns across datasets
      all_columns = train_df.columns

      val_df = val_df.reindex(columns=all_columns, fill_value=0)
      test_df = test_df.reindex(columns=all_columns, fill_value=0)

      return train_df, val_df, test_df

    def normalize_features(self, train_df, val_df, test_df, features, feature_range=(-1, 1)):

        scaler = MinMaxScaler(feature_range=feature_range)

        # Fit only on training data
        train_df[features] = scaler.fit_transform(
            train_df[features]
        )

        # Transform validation and test data
        val_df[features] = scaler.transform(
            val_df[features]
        )

        test_df[features] = scaler.transform(
            test_df[features]
        )

        return train_df, val_df, test_df, scaler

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