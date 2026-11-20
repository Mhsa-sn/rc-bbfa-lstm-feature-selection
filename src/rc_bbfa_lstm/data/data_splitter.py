import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from sklearn.preprocessing import MinMaxScaler

class DataSplitter:

    def split_time_series(self, df, train_ratio=0.70, val_ratio=0.15):

      # Check ratios
      if train_ratio <= 0 or val_ratio <= 0:
          raise ValueError("Ratios must be positive.")

      if train_ratio + val_ratio >= 1:
          raise ValueError("Sum of train and validation ratios must be less than 1.")

      # Sort data chronologically
      df = df.sort_values('dteday').reset_index(drop=True)

      # Calculate split indices
      train_size = int(len(df) * train_ratio)
      val_size = int(len(df) * val_ratio)

      # Split data
      train_df = df.iloc[:train_size].copy()

      val_df = df.iloc[train_size:train_size + val_size].copy()

      test_df = df.iloc[train_size + val_size:].copy()

      # Print information
      print(f"Total samples: {len(df)}")
      print(f"Train samples: {len(train_df)}")
      print(f"Validation samples: {len(val_df)}")
      print(f"Test samples: {len(test_df)}")

      return train_df, val_df, test_df

    def check_split_dates(self, train_df, val_df, test_df):
      for name, data in [
          ('Train', train_df),
          ('Validation', val_df),
          ('Test', test_df)
      ]:
          print(f"\n{name}:")
          print(f"Start: {data['dteday'].min()}")
          print(f"End:   {data['dteday'].max()}")


    import numpy as np

    def split_sequence(self, X, y, window_size=10, history=None):

        # Combine previous history with current data
        if history is not None:

            X_combined = pd.concat(
                [history['X'], X],
                axis=0
            )

            y_combined = pd.concat(
                [history['y'], y],
                axis=0
            )

        else:
            X_combined = X.copy()
            y_combined = y.copy()

        X_seq = []
        y_seq = []

        # Generate sequences
        for i in range(len(X_combined) - window_size):

            # Only predict targets belonging to current dataset
            target_idx = i + window_size

            if target_idx < len(history['X']) if history is not None else False:
                continue

            seq_x = X_combined.iloc[i:target_idx].values

            seq_y = y_combined.iloc[target_idx]

            X_seq.append(seq_x)
            y_seq.append(seq_y)

        return np.array(X_seq), np.array(y_seq)



    def split_features_target(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        target_column: str = "cnt",
        exclude_columns: list = None
    ):
        """
        Splits train, validation, and test DataFrames
        into features (X) and target (y).
        """

        if exclude_columns is None:
            exclude_columns = ["dteday"]

        # Check target column
        for name, df in [
            ("train", train_df),
            ("validation", val_df),
            ("test", test_df)
        ]:
            if target_column not in df.columns:
                raise ValueError(
                    f"Target column '{target_column}' "
                    f"not found in {name} dataset."
                )

        # Feature columns
        excluded = [target_column] + exclude_columns

        feature_columns = [
            col for col in train_df.columns
            if col not in excluded
        ]

        # Ensure consistent features across datasets
        for name, df in [
            ("validation", val_df),
            ("test", test_df)
        ]:
            missing = [
                col for col in feature_columns
                if col not in df.columns
            ]

            if missing:
                raise ValueError(
                    f"Missing features in {name} dataset: {missing}"
                )

        # Train
        X_train = train_df[feature_columns].copy()
        y_train = train_df[target_column].copy()

        # Validation
        X_val = val_df[feature_columns].copy()
        y_val = val_df[target_column].copy()

        # Test
        X_test = test_df[feature_columns].copy()
        y_test = test_df[target_column].copy()

        # Check shapes
        print(f"X_train: {X_train.shape}")
        print(f"y_train: {y_train.shape}")

        print(f"X_val:   {X_val.shape}")
        print(f"y_val:   {y_val.shape}")

        print(f"X_test:  {X_test.shape}")
        print(f"y_test:  {y_test.shape}")

        return (
            X_train, y_train,
            X_val, y_val,
            X_test, y_test
        )

    
    def validate_sequences(
        self,
        X_train_seq,
        X_val_seq,
        X_test_seq,
        y_train_seq,
        y_val_seq,
        y_test_seq,
        lookback=10
    ):
        """
        Validates train, validation, and test sequences
        for time series deep learning models.
        """

        # Print dataset information
        print("Number of input features:", X_train_seq.shape[2])
        print("Lookback window:", X_train_seq.shape[1])

        print("Train samples:", len(X_train_seq))
        print("Validation samples:", len(X_val_seq))
        print("Test samples:", len(X_test_seq))

        # Check input dimensions
        assert X_train_seq.ndim == 3, "X_train must be 3D"
        assert X_val_seq.ndim == 3, "X_val must be 3D"
        assert X_test_seq.ndim == 3, "X_test must be 3D"

        # Check lookback window
        assert X_train_seq.shape[1] == lookback
        assert X_val_seq.shape[1] == lookback
        assert X_test_seq.shape[1] == lookback

        # Check number of features
        assert X_train_seq.shape[2] == X_val_seq.shape[2]
        assert X_train_seq.shape[2] == X_test_seq.shape[2]

        # Check target dimensions
        assert y_train_seq.ndim == 1
        assert y_val_seq.ndim == 1
        assert y_test_seq.ndim == 1

        # Check number of samples
        assert len(X_train_seq) == len(y_train_seq)
        assert len(X_val_seq) == len(y_val_seq)
        assert len(X_test_seq) == len(y_test_seq)

        print("All input validation checks passed!")

