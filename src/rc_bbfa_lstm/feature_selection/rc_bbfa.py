import random
import numpy as np


class RCBBFA:
    """
    Return-Cost-Based Binary Firefly Algorithm for feature selection.

    Candidate row format:
        [binary feature mask..., validation_fitness, number_of_features]

    Both objectives are minimized:
        1) validation_fitness
        2) number_of_selected_features
    """

    @staticmethod
    def set_perato(LBEST):
        """Return indices of non-dominated candidates (Pareto front)."""
        LBEST = np.asarray(LBEST, dtype=float)
        if LBEST.ndim != 2 or LBEST.shape[1] < 3:
            raise ValueError(
                "LBEST must be a 2D array: feature mask + fitness + feature count."
            )

        n = LBEST.shape[0]
        front = []

        for i in range(n):
            dominated = False
            for j in range(n):
                if i == j:
                    continue

                # Both objectives are minimized.
                no_worse = (
                    LBEST[j, -2] <= LBEST[i, -2]
                    and LBEST[j, -1] <= LBEST[i, -1]
                )
                strictly_better = (
                    LBEST[j, -2] < LBEST[i, -2]
                    or LBEST[j, -1] < LBEST[i, -1]
                )

                if no_worse and strictly_better:
                    dominated = True
                    break

            if not dominated:
                front.append(i)

        return front

    @staticmethod
    def _repair_empty_mask(mask):
        """Ensure that at least one feature is selected."""
        mask = np.asarray(mask, dtype=np.int8).copy()
        if mask.sum() == 0:
            mask[np.random.randint(0, len(mask))] = 1
        return mask

    def up_position(self, LBEST, tmpf, evaluation_func):
        """
        Generate/evaluate offspring, then retain the best population_size rows.

        Parameters
        ----------
        LBEST : ndarray
            Current evaluated population. Last two columns are fitness and
            selected-feature count.
        tmpf : float
            Per-bit mutation probability.
        evaluation_func : callable
            Function accepting a 2D binary population and returning evaluated
            rows in the same format as LBEST.
        """
        LBEST = np.asarray(LBEST, dtype=float)
        if LBEST.ndim != 2 or LBEST.shape[0] == 0 or LBEST.shape[1] < 3:
            raise ValueError("LBEST must be a non-empty 2D evaluated population.")

        if not 0.0 <= tmpf <= 1.0:
            raise ValueError("tmpf must be between 0 and 1.")

        pop_size = LBEST.shape[0]
        n_features = LBEST.shape[1] - 2
        pareto_indices = self.set_perato(LBEST)
        new_population = []

        for i in range(pop_size):
            # Prefer another Pareto candidate as leader, when available.
            possible_leaders = [idx for idx in pareto_indices if idx != i]
            if not possible_leaders:
                possible_leaders = pareto_indices

            leader_idx = random.choice(possible_leaders)
            parent = LBEST[i, :n_features].astype(np.int8)
            leader = LBEST[leader_idx, :n_features].astype(np.int8)

            # Hamming distance normalized to [0, 1].
            distance = np.mean(parent != leader)
            beta = 0.5 / (1.0 + distance)

            child = parent.copy()
            move_mask = np.random.random(n_features) < beta
            child[move_mask] = leader[move_mask]

            mutation_mask = np.random.random(n_features) < tmpf
            child[mutation_mask] = 1 - child[mutation_mask]
            child = self._repair_empty_mask(child)

            new_population.append(child)

        offspring = np.asarray(
            evaluation_func(np.asarray(new_population, dtype=np.int8)),
            dtype=float
        )

        if offspring.ndim != 2 or offspring.shape[1] != LBEST.shape[1]:
            raise ValueError(
                "evaluation_func must return rows with the same number of "
                "columns as LBEST (mask + fitness + feature count)."
            )

        combined = np.vstack([LBEST, offspring])

        # Primary key: validation fitness; tie-breaker: fewer selected features.
        order = np.lexsort((combined[:, -1], combined[:, -2]))
        next_population = combined[order[:pop_size]].copy()
        best = next_population[0].copy()

        return next_population, best

    def initialize(self, pop_size, n_features, evaluation_func, random_state=42):
        """Create and evaluate the initial binary population."""
        if pop_size < 1 or n_features < 1:
            raise ValueError("pop_size and n_features must both be positive.")

        rng = np.random.default_rng(random_state)
        initial_pop = rng.integers(
            0, 2, size=(pop_size, n_features), dtype=np.int8
        )

        for i in range(pop_size):
            initial_pop[i] = self._repair_empty_mask(initial_pop[i])

        LBEST = np.asarray(evaluation_func(initial_pop), dtype=float)
        if LBEST.shape != (pop_size, n_features + 2):
            raise ValueError(
                "evaluation_func must return shape "
                f"({pop_size}, {n_features + 2}); got {LBEST.shape}."
            )

        order = np.lexsort((LBEST[:, -1], LBEST[:, -2]))
        LBEST = LBEST[order].copy()
        return LBEST, LBEST[0].copy()

    def run(
        self,
        pop_size,
        n_features,
        iterations,
        evaluation_func,
        mutation_start=0.10,
        mutation_end=0.01,
        random_state=42,
        verbose=True
    ):
        """Run the search and return final population, best row, and history."""
        if iterations < 1:
            raise ValueError("iterations must be at least 1.")

        LBEST, best = self.initialize(
            pop_size, n_features, evaluation_func, random_state
        )
        history = [best.copy()]

        if verbose:
            print("Initial best fitness:", f"{best[-2]:.6f}")
            print("Initial selected features:", int(best[-1]), "/", n_features)

        for iteration in range(1, iterations):
            if iterations == 1:
                mutation_rate = mutation_end
            else:
                fraction = iteration / iterations
                mutation_rate = (
                    mutation_start
                    + fraction * (mutation_end - mutation_start)
                )

            LBEST, best = self.up_position(
                LBEST, mutation_rate, evaluation_func
            )
            history.append(best.copy())

            if verbose:
                print(
                    f"Iteration {iteration}/{iterations - 1} | "
                    f"Fitness: {best[-2]:.6f} | "
                    f"Selected features: {int(best[-1])}/{n_features} | "
                    f"Mutation: {mutation_rate:.4f}"
                )

        return LBEST, best, np.asarray(history)
