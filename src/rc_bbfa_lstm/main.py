
from pathlib import Path
import numpy as np

from rc_bbfa_lstm.pipeline import run_experiment


def main():

    print("=" * 60)
    print("RC-BBFA-LSTM FEATURE SELECTION")
    print("=" * 60)

    # Run experiment
    results = run_experiment()

    # Create output directory
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Extract results
    best_solution = results["best_solution"]
    history = results["convergence_history"]

    # Extract selected features
    number_of_features = len(best_solution) - 1

    selected_features = np.where(
        best_solution[:number_of_features] == 1
    )[0]

    best_mse = best_solution[number_of_features]

    # Save results
    np.save(output_dir / "best_solution.npy", best_solution)

    np.save(
        output_dir / "selected_features.npy",
        selected_features
    )

    np.save(
        output_dir / "convergence_history.npy",
        np.asarray(history)
    )

    # Display results
    print("\nEXPERIMENT COMPLETED")
    print("-" * 60)
    print("Selected feature indices:", selected_features)
    print("Number of selected features:", len(selected_features))
    print("Best MSE:", best_mse)
    print("Results saved in:", output_dir.resolve())


if __name__ == "__main__":
    main()
