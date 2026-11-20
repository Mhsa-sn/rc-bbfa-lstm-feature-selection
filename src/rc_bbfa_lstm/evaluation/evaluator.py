
import numpy as np
import tensorflow as tf

from sklearn.metrics import mean_squared_error
from tensorflow.keras.callbacks import EarlyStopping

from rc_bbfa_lstm.models.lstm_model import LSTMModel


class FeatureSelectionEvaluator:

    def __init__(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        search_epochs=15,
        batch_size=64,
        patience=3,
        feature_penalty=0.001,
        random_state=42
    ):

        self.X_train = X_train
        self.y_train = y_train

        self.X_val = X_val
        self.y_val = y_val

        self.search_epochs = search_epochs
        self.batch_size = batch_size
        self.patience = patience

        self.feature_penalty = feature_penalty
        self.random_state = random_state

        self.n_features = X_train.shape[2]

        self.lstm_model = LSTMModel()

        # Cache to avoid evaluating duplicate masks
        self.fitness_cache = {}

    def model_result(self, mask):

        mask = np.asarray(mask, dtype=bool).copy()

        if mask.sum() == 0:
            return np.inf

        if len(mask) != self.n_features:
            raise ValueError("Invalid feature mask length.")

        key = tuple(mask.astype(int))

        if key in self.fitness_cache:
            return self.fitness_cache[key]

        # Select input features
        X_train_selected = self.X_train[:, :, mask]
        X_val_selected = self.X_val[:, :, mask]

        # Reproducibility
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.random_state)

        # Create model
        model = self.lstm_model.create_model(
            X_train_selected
        )

        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )

        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=self.patience,
            restore_best_weights=True
        )

        # Train candidate model
        model.fit(
            X_train_selected,
            self.y_train,
            validation_data=(
                X_val_selected,
                self.y_val
            ),
            epochs=self.search_epochs,
            batch_size=self.batch_size,
            callbacks=[early_stop],
            shuffle=False,
            verbose=0
        )

        # Validation prediction
        val_predictions = model.predict(
            X_val_selected,
            verbose=0
        ).reshape(-1)

        val_mse = mean_squared_error(
            self.y_val,
            val_predictions
        )

        # Fitness calculation
        fitness = float(
            val_mse +
            self.feature_penalty *
            (mask.sum() / self.n_features)
        )

        self.fitness_cache[key] = fitness

        del model
        tf.keras.backend.clear_session()

        return fitness

    def evaluate(self, population):

        population = np.asarray(
            population,
            dtype=np.int8
        )

        pop_rows, pop_cols = population.shape

        evaluated = np.zeros(
            (pop_rows, pop_cols + 2),
            dtype=float
        )

        evaluated[:, :pop_cols] = population

        for i in range(pop_rows):

            mask = population[i].copy()

            # Ensure at least one selected feature
            if mask.sum() == 0:
                mask[np.random.randint(0, pop_cols)] = 1

            fitness = self.model_result(mask)

            evaluated[i, pop_cols] = fitness

            evaluated[i, pop_cols + 1] = mask.sum()

            # Store repaired mask
            evaluated[i, :pop_cols] = mask

        return evaluated
