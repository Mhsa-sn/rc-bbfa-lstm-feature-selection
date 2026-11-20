from pathlib import Path
import numpy as np

from rc_bbfa_lstm.pipeline import run_experiment

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
tf.get_logger().setLevel("ERROR")
import warnings
warnings.filterwarnings("ignore", category=UserWarning)


def main():

    print("=" * 65)
    print("RC-BBFA-LSTM FEATURE SELECTION")
    print("=" * 65)

    # ==========================================
    # 1. Run Experiment
    # ==========================================

    results = run_experiment()

    # ==========================================
    # 2. Create Output Directory
    # ==========================================

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    # ==========================================
    # 3. Extract Results
    # ==========================================

    best_mask = results["best_mask"]

    selected_features = results["selected_features"]

    search_history = results["search_history"]

    comparison_df = results["comparison"]

    # Fitness and number of selected features
    best_fitness = search_history[-1, -2]

    number_of_features = int(best_mask.sum())

    selected_indices = np.where(best_mask)[0]

    # ==========================================
    # 4. Save Feature Selection Results
    # ==========================================

    np.save(
        output_dir / "best_solution.npy",
        search_history[-1]
    )

    np.save(
        output_dir / "selected_features.npy",
        selected_indices
    )

    np.save(
        output_dir / "convergence_history.npy",
        np.asarray(search_history)
    )

    np.save(
        output_dir / "best_feature_mask.npy",
        best_mask
    )

    # ==========================================
    # 5. Save Selected Feature Names
    # ==========================================

    with open(
        output_dir / "selected_feature_names.txt",
        "w",
        encoding="utf-8"
    ) as file:

        for feature in selected_features:
            file.write(feature + "\n")

    # ==========================================
    # 6. Save Model Comparison
    # ==========================================

    comparison_df.to_csv(
        output_dir / "model_comparison.csv",
        index=False
    )

    # ==========================================
    # 7. Display Results
    # ==========================================

    print("\nEXPERIMENT COMPLETED")
    print("-" * 65)

    print("\nSelected feature indices:")
    print(selected_indices)

    print("\nSelected feature names:")
    for feature in selected_features:
        print("-", feature)

    print("\nNumber of selected features:", number_of_features)

    print("Best validation fitness:", best_fitness)

    print("\nModel Comparison:")
    print(comparison_df.to_string(index=False))

    print("\nResults saved in:")
    print(output_dir.resolve())

    print("=" * 65)


if __name__ == "__main__":
    main()
