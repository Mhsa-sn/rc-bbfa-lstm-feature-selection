
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from keras.models import Sequential
from keras.layers import Dense, LSTM
from keras import backend as K

from sklearn.metrics import mean_squared_error


def soft_acc(y_true, y_pred):
    return K.mean(
        K.equal(K.round(y_true), K.round(y_pred))
    )


class LSTMModel:
    """LSTM model for time-series prediction."""

    def create_model(self, X_train):
        model = Sequential()

        model.add(
            LSTM(
                128,
                return_sequences=True,
                input_shape=(X_train.shape[1], X_train.shape[2])
            )
        )

        model.add(LSTM(64, return_sequences=False))
        model.add(Dense(25))
        model.add(Dense(1))

        return model

    def train_and_predict(
        self,
        X_train,
        y_train,
        X_test,
        y_test,
        epoch,
        batch_size
    ):
        print("number of features:", X_train.shape[2])

        model = self.create_model(X_train)

        model.compile(
            optimizer='adam',
            loss='mean_squared_error',
            metrics=[soft_acc]
        )

        history = model.fit(
            X_train,
            y_train,
            batch_size=batch_size,
            epochs=epoch,
            validation_data=(X_test, y_test)
        )

        predictions = model.predict(X_test)

        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(np.mean((predictions - y_test) ** 2))

        print("RMSE=", rmse)

        return predictions, history, model, mse, rmse

    def plot_history(self, history):
        pd.DataFrame(history.history).plot()
        plt.show()

        print(history.history.keys())

        plt.plot(history.history['soft_acc'])
        plt.plot(history.history['val_soft_acc'])
        plt.title('model accuracy')
        plt.ylabel('accuracy')
        plt.xlabel('epoch')
        plt.legend(['train', 'validation'], loc='upper left')
        plt.show()

        plt.plot(history.history['loss'])
        plt.plot(history.history['val_loss'])
        plt.title('model loss')
        plt.ylabel('loss')
        plt.xlabel('epoch')
        plt.legend(['train', 'validation'], loc='upper left')
        plt.show()
