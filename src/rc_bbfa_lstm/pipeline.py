
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from rc_bbfa_lstm.data.data_loader import DataLoader
from rc_bbfa_lstm.data.data_splitter import DataSplitter
from rc_bbfa_lstm.data.preprocessor import DataPreprocessor

from rc_bbfa_lstm.models.lstm_model import LSTMModel

from rc_bbfa_lstm.evaluation.evaluator import (
    FeatureSelectionEvaluator
)

from rc_bbfa_lstm.feature_selection.rc_bbfa import RCBBFA

from rc_bbfa_lstm.visualization.plots import DataVisualizer


def run_experiment(
    window_size=10,
    epochs=100,
    batch_size=128,
    search_epochs=15,
    search_batch_size=64,
    pop_size=8,
    iterations=6,
    random_state=42
):

    tf.keras.utils.set_random_seed(random_state)
    np.random.seed(random_state)

    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)

    # ==========================================
    # 1. Load Data
    # ==========================================

    loader = DataLoader()

    df, backup, hour_df, hour_backup = loader.load_data()

    # ==========================================
    # 2. Preprocessing
    # ==========================================

    preprocessor = DataPreprocessor()

    df = preprocessor.check_data(df)

    df = preprocessor.cyclical_encoding(df)

    # ==========================================
    # 3. Time Series Split
    # ==========================================

    splitter = DataSplitter()

    train_df, val_df, test_df = (
        splitter.split_time_series(df)
    )

    splitter.check_split_dates(
        train_df,
        val_df,
        test_df
    )

    # ==========================================
    # 4. Feature Scaling
    # ==========================================

    continuous_features = [
        'temp',
        'atemp',
        'hum',
        'windspeed'
    ]

    (
        train_df,
        val_df,
        test_df,
        feature_scaler
    ) = preprocessor.normalize_features(
        train_df,
        val_df,
        test_df,
        continuous_features,
        feature_range=(-1, 1)
    )

    # ==========================================
    # 5. One-Hot Encoding
    # ==========================================

    train_df, val_df, test_df = (
        preprocessor.one_hot_encoding(
            train_df,
            val_df,
            test_df,
            features=['weathersit']
        )
    )

    # ==========================================
    # 6. Target Scaling
    # ==========================================

    (
        train_df,
        val_df,
        test_df,
        target_scaler
    ) = preprocessor.normalize_features(
        train_df,
        val_df,
        test_df,
        features=['cnt'],
        feature_range=(-1, 1)
    )

    # ==========================================
    # 7. Split Features and Target
    # ==========================================

    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test
    ) = splitter.split_features_target(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df
    )

    feature_names = list(X_train.columns)

    # ==========================================
    # 8. Generate Sequences
    # ==========================================

    X_train_seq, y_train_seq = splitter.split_sequence(
        X_train,
        y_train,
        window_size=window_size
    )

    train_history = {
        'X': X_train.iloc[-window_size:],
        'y': y_train.iloc[-window_size:]
    }

    X_val_seq, y_val_seq = splitter.split_sequence(
        X_val,
        y_val,
        window_size=window_size,
        history=train_history
    )

    val_history = {
        'X': X_val.iloc[-window_size:],
        'y': y_val.iloc[-window_size:]
    }

    X_test_seq, y_test_seq = splitter.split_sequence(
        X_test,
        y_test,
        window_size=window_size,
        history=val_history
    )

    splitter.validate_sequences(
        X_train_seq=X_train_seq,
        X_val_seq=X_val_seq,
        X_test_seq=X_test_seq,
        y_train_seq=y_train_seq,
        y_val_seq=y_val_seq,
        y_test_seq=y_test_seq,
        lookback=window_size
    )

    print("\nSequence shapes:")
    print("Train:", X_train_seq.shape)
    print("Validation:", X_val_seq.shape)
    print("Test:", X_test_seq.shape)

    # ==========================================
    # 9. Baseline LSTM
    # ==========================================

    print("\n========== BASELINE LSTM ==========")

    lstm = LSTMModel()

    (
        base_predictions,
        base_y_test_original,
        base_history,
        base_model,
        base_mse,
        base_rmse,
        base_mae,
        base_r2
    ) = lstm.predict(
        X_train_seq,
        y_train_seq,
        X_val_seq,
        y_val_seq,
        X_test_seq,
        y_test_seq,
        target_scaler,
        epochs=epochs,
        batch_size=batch_size
    )

    visualizer = DataVisualizer()

    visualizer.plot_history(
        history=base_history,
        filename="baseline_lstm_history"
    )

    visualizer.plot_predictions(
        y_actual=base_y_test_original,
        y_predicted=base_predictions,
        model_name="Baseline LSTM",
        filename="baseline_lstm_predictions"
    )

    baseline_results = {
        'Model': 'Baseline LSTM',
        'Features': X_train_seq.shape[2],
        'Selected feature names': ', '.join(feature_names),
        'Lookback': window_size,
        'MSE': base_mse,
        'RMSE': base_rmse,
        'MAE': base_mae,
        'R2': base_r2
    }

    # ==========================================
    # 10. Feature Selection Evaluator
    # ==========================================

    print("\n========== RC-BBFA FEATURE SELECTION ==========")

    evaluator = FeatureSelectionEvaluator(
        X_train=X_train_seq,
        y_train=y_train_seq,
        X_val=X_val_seq,
        y_val=y_val_seq,
        search_epochs=search_epochs,
        batch_size=search_batch_size,
        patience=3,
        random_state=random_state
    )

    # ==========================================
    # 11. Run RC-BBFA
    # ==========================================

    optimizer = RCBBFA()

    final_population, best, search_history = optimizer.run(
        pop_size=pop_size,
        n_features=X_train_seq.shape[2],
        iterations=iterations,
        evaluation_func=evaluator.evaluate,
        mutation_start=0.10,
        mutation_end=0.01,
        random_state=random_state,
        verbose=True
    )

    best_mask = best[:-2].astype(bool)

    selected_features = [
        name
        for name, selected in zip(feature_names, best_mask)
        if selected
    ]

    print("\nSelected features:")
    print(selected_features)

    print("Best validation fitness:", best[-2])
    print("Number of selected features:", int(best[-1]))

    # ==========================================
    # 12. Optimized LSTM
    # ==========================================

    print("\n========== OPTIMIZED LSTM ==========")

    X_train_opt = X_train_seq[:, :, best_mask]
    X_val_opt = X_val_seq[:, :, best_mask]
    X_test_opt = X_test_seq[:, :, best_mask]

    (
        predictions_opt,
        y_test_original_opt,
        history_opt,
        model_opt,
        mse_opt,
        rmse_opt,
        mae_opt,
        r2_opt
    ) = lstm.predict(
        X_train_opt,
        y_train_seq,
        X_val_opt,
        y_val_seq,
        X_test_opt,
        y_test_seq,
        target_scaler,
        epochs=epochs,
        batch_size=batch_size
    )

    visualizer.plot_history(
        history=history_opt,
        filename="optimized_lstm_history"
    )

    visualizer.plot_predictions(
        y_actual=y_test_original_opt,
        y_predicted=predictions_opt,
        model_name="RC-BBFA + LSTM",
        filename="optimized_lstm_predictions"
    )

    # ==========================================
    # 13. Compare Results
    # ==========================================

    optimized_results = {
        'Model': 'RC-BBFA + LSTM',
        'Features': int(best_mask.sum()),
        'Selected feature names': ', '.join(selected_features),
        'Lookback': window_size,
        'MSE': mse_opt,
        'RMSE': rmse_opt,
        'MAE': mae_opt,
        'R2': r2_opt
    }

    comparison_df = pd.DataFrame([
        baseline_results,
        optimized_results
    ])

    print("\n========== FINAL COMPARISON ==========")

    print(comparison_df.to_string(index=False))

    # ==========================================
    # 14. Save Results
    # ==========================================

    comparison_df.to_csv(
        output_dir / "model_comparison.csv",
        index=False
    )

    pd.DataFrame(
        search_history,
        columns=feature_names + ['fitness', 'n_selected']
    ).to_csv(
        output_dir / "feature_selection_history.csv",
        index=False
    )

    pd.DataFrame(
        [best],
        columns=feature_names + ['fitness', 'n_selected']
    ).to_csv(
        output_dir / "best_features.csv",
        index=False
    )

    base_model.save(output_dir / "baseline_lstm.keras")
    model_opt.save(output_dir / "optimized_lstm.keras")

    # ==========================================
    # 15. Return Experiment Results
    # ==========================================

    return {
        'baseline_results': baseline_results,
        'optimized_results': optimized_results,
        'comparison': comparison_df,
        'best_mask': best_mask,
        'selected_features': selected_features,
        'search_history': search_history,
        'baseline_model': base_model,
        'optimized_model': model_opt,
        'baseline_predictions': base_predictions,
        'optimized_predictions': predictions_opt,
        'y_test_original': base_y_test_original,
        'target_scaler': target_scaler,
        'feature_scaler': feature_scaler
    }
