
import math
import random
import numpy as np


class RCBBFA:
    """Return-Cost-Based Binary Firefly Algorithm for feature selection."""

    def set_perato(self, parent, LBEST, pop_cols):
        r = LBEST.shape[0]
        c = LBEST.shape[1]

        MR = np.zeros((r, 2))

        for i in range(r):
            diff = np.subtract(
                parent[1:c-2],
                LBEST[i, 1:c-2]
            )

            diffAbs = np.abs(diff)

            MR[i][0] = 1 / np.sum(diffAbs)

            MR[i][1] = LBEST[i, c-2] - parent[c-2]

        set_ = []

        for i in range(r):
            fly = 0

            for j in range(r):
                if (
                    i != j
                    and MR[j, 0] > MR[i, 0]
                    and MR[j, 1] > MR[i, 1]
                ):
                    fly = 1
                    break

            if fly == 0:
                set_.append(i)

        del MR

        return set_

    def up_position(self, LBEST, k, pop, df, tmpf, evaluation_func):
        r = LBEST.shape[0]
        c = LBEST.shape[1]

        pop_size, pop_cols = pop.shape

        maxa = np.min(LBEST[:, pop_cols])

        for i in range(pop_size):

            set_ = self.set_perato(
                LBEST[i],
                LBEST,
                pop_cols
            )

            rand = round(random.random(), 4)
            s1 = math.ceil(rand * len(set_))
            s2 = set_[s1 - 1]

            diff = np.subtract(
                LBEST[i, 1:c-2],
                LBEST[s2, 1:c-2]
            )

            diffAbs = np.abs(diff)

            r = np.sum(diffAbs)
            r1 = 1 / (r + 1)

            diff2 = np.subtract(
                LBEST[s2, c-2],
                LBEST[i, c-2]
            )

            r2 = diff2 / (maxa - LBEST[i, c-2] + 0.01)

            r3 = r1 + r2

            beta = 0.5 * r3

            npop = np.zeros((1, k))

            for j in range(1, k-1):
                rand2 = round(random.random(), 4)

                if beta > rand2:
                    npop[0, j] = LBEST[s2, j]
                else:
                    npop[0, j] = LBEST[i, j]

                rand3 = round(random.random(), 4)

                if tmpf > rand3:
                    npop[0, j] = 1 - npop[0, j]

            #neff = evaluation_func(npop, df, k)
            neff = evaluation_func(npop, df)

            if (
                neff[0, k] < LBEST[i, k]
                or (
                    neff[0, k+1] < LBEST[i, k+1]
                    and neff[0, k] == LBEST[i, k]
                )
            ):
                LBEST[i] = neff

        sorted_indices = np.argsort(LBEST[:, k])
        sortedLBEST = LBEST[sorted_indices]

        best = sortedLBEST[0]

        del neff, sorted_indices, sortedLBEST

        return LBEST, best
