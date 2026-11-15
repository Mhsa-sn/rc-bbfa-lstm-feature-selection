
'''import numpy as np
#from rc_bbfa_lstm.data.data_loader import DataLoader
from data.data_loader import DataLoader
from visualization.plots import DataVisualizer
loader = DataLoader()
file_path=""
df, backup = loader.load_data()
print(df.head())
print(backup.head())
print(df.isna().sum())'''


'''visualizer= DataVisualizer()
visualizer.show_data(df, 'cnt')
visualizer.show_features(df)
visualizer.show_all_features_once(df)'''



import numpy as np

from rc_bbfa_lstm.config import (
    WINDOW_SIZE,
    EPOCHS,
    BATCH_SIZE,
    POPULATION_SIZE,
    MAX_ITERATIONS,
    INITIAL_MUTATION_PROBABILITY,
    FINAL_MUTATION_PROBABILITY,
)

from rc_bbfa_lstm.data.data_loader import DataLoader
from rc_bbfa_lstm.preprocessing.preprocessor import DataPreprocessor
from rc_bbfa_lstm.evaluation.evaluator import FeatureSelectionEvaluator
from rc_bbfa_lstm.feature_selection.rc_bbfa import RCBBFA


def run_experiment():

    #Load and preprocess data
    loader = DataLoader()
    preprocessor = DataPreprocessor()

    df, backup = loader.load_data()
    df = preprocessor.standard_scaler(df)

    # Initialize components
    evaluator = FeatureSelectionEvaluator(
        window_size=WINDOW_SIZE,
        epoch=EPOCHS,
        batch_size=BATCH_SIZE
    )

    algorithm = RCBBFA()

    # Initial population
    columns = len(df.columns)

    population = np.random.randint(
        2,
        size=(POPULATION_SIZE, columns)
    )

    LBEST = evaluator.evaluate(population, df)

    # Sort initial population by MSE
    sorted_indices = np.argsort(LBEST[:, columns])
    LBEST = LBEST[sorted_indices]

    best = LBEST[0]

    # Main optimization loop
    t = 1
    convergence_history = []

    while t < MAX_ITERATIONS:

        print("*" * 80)
        print("Iteration:", t)

        old_best = best.copy()

        tmpf = (
            INITIAL_MUTATION_PROBABILITY
            - (INITIAL_MUTATION_PROBABILITY - FINAL_MUTATION_PROBABILITY)
            * (t / MAX_ITERATIONS)
        )

        LBEST, best = algorithm.up_position(
            LBEST,
            columns,
            population,
            df,
            tmpf,
            evaluator.evaluate
        )

        convergence_history.append(best.copy())

        print("BEST FITNESS:", best[columns])

        t += 1

    return {
        "best_solution": best,
        "population_results": LBEST,
        "convergence_history": convergence_history,
        "original_data": backup,
    }
