import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

tf.keras.utils.set_random_seed(42)



class LSTMModel:
    """LSTM model for time-series prediction."""

    def create_model(self, X_train):
        model = Sequential()

        # Define input shape explicitly
        model.add(
            tf.keras.Input(
                shape=(X_train.shape[1], X_train.shape[2])
            )
        )

        model.add(
            LSTM(
                64,
                return_sequences=True,
                kernel_regularizer=l2(0.001)
            )
        )

        model.add(Dropout(0.2))

        model.add(
            LSTM(
                32,
                return_sequences=False,
                kernel_regularizer=l2(0.001)
            )
        )

        model.add(Dropout(0.2))

        model.add(Dense(32, activation='relu'))

        model.add(Dense(16, activation='relu'))

        model.add(Dense(1))

        return model

    def predict(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        target_scaler,
        epochs=100,
        batch_size=32
    ):

        print("Number of features:", X_train.shape[2])

        # Create model
        model = self.create_model(X_train)

        # Compile
        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )

        # Early stopping
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )

        # Train
        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            shuffle=False,
            verbose=1
        )

        # Predict on test data
        predictions_scaled = model.predict(X_test)

        # Inverse scaling
        predictions = target_scaler.inverse_transform(
            predictions_scaled.reshape(-1, 1)
        )

        y_test_original = target_scaler.inverse_transform(
            y_test.reshape(-1, 1)
        )

        # Evaluation
        mse = mean_squared_error(
            y_test_original,
            predictions
        )

        rmse = np.sqrt(mse)

        mae = mean_absolute_error(
            y_test_original,
            predictions
        )

        r2 = r2_score(
            y_test_original,
            predictions
        )

        print("\nTest Results:")
        print("-----------------------")
        print(f"MSE  : {mse:.4f}")
        print(f"RMSE : {rmse:.4f}")
        print(f"MAE  : {mae:.4f}")
        print(f"R2   : {r2:.4f}")

        return (
            predictions,
            y_test_original,
            history,
            model,
            mse,
            rmse,
            mae,
            r2
        )

    
