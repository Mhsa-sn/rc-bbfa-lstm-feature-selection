
import numpy as np

from rc_bbfa_lstm.models.lstm_model import LSTMModel


class FeatureSelectionEvaluator:
    def __init__(self, window_size=10, epoch=8, batch_size=64):
        self.window_size = window_size
        self.epoch = epoch
        self.batch_size = batch_size
        self.lstm_model = LSTMModel()

    @staticmethod
    def split_sequence(sequence, window_size):
        X = []
        y = []

        for i in range(len(sequence)):
            end_idx = i + window_size

            if end_idx > len(sequence) - 1:
                break

            seq_x = sequence.iloc[i:end_idx, 1:]
            seq_y = sequence.iloc[end_idx, 0]

            X.append(seq_x)
            y.append(seq_y)

        return np.array(X), np.array(y)

    def model_result(self, pop, df):
        print(pop)

        r, c = df.shape
        window_size = self.window_size

        # Ensure the response column is selected
        pop[0] = 1

        data = df.copy()

        cols_to_remove = data.columns[pop == 0]
        data.drop(cols_to_remove, axis=1, inplace=True)

        # Training data
        train = data.iloc[:-int(r / 10)]

        X_train, y_train = self.split_sequence(
            train, window_size=window_size
        )

        # Test data
        z = int(r / 10) + window_size
        test = data.iloc[-z:]

        X_test, y_test = self.split_sequence(
            test, window_size=window_size
        )

        predictions, history, model, mse, rmse = (
            self.lstm_model.train_and_predict(
                X_train,
                y_train,
                X_test,
                y_test,
                self.epoch,
                self.batch_size
            )
        )

        del model, history, predictions, rmse
        del X_train, y_train, X_test, y_test, data

        return mse

    def evaluate(self, pop, df):
        pop_rows, pop_cols = pop.shape

        eff = np.zeros((pop_rows, pop_cols + 2))
        eff[:, :pop_cols] = pop

        for i in range(pop_rows):
            eff[i, pop_cols] = self.model_result(pop[i], df)
            eff[i, pop_cols + 1] = np.sum(eff[i, :pop_cols])

        return eff
