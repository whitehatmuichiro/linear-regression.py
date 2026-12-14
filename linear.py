import numpy as np
from sympy import Symbol, solve, diff


class LinearRegression:
    def __init__(self):
        self.w = {}

    def fit(self, x, y):
        for i in np.arange(x.shape[1] + 1):
            self.w[f"w{i}"] = Symbol(f"w{i}")
        e = 0
        for i in range(len(x)):
            yp = 0
            for j in np.arange(len(self.w)):
                if j == 0:
                    yp += self.w[f"w{j}"]
                else:
                    yp += self.w[f"w{j}"] * x[i][j-1]
            e += (yp-y[i]) ** 2
        eq = []
        for i in np.arange(len(self.w)):
            eq.append(diff(e, self.w[f"w{i}"]))
        w = solve(eq, list(self.w.keys()))
        for i in np.arange(len(self.w)):
            self.w[f"w{i}"] = w[self.w[f"w{i}"]]

    def predict(self, x):
        def prediction(features):
            yp = 0
            for i in np.arange(len(self.w)):
                if i == 0:
                    yp += self.w[f"w{i}"]
                else:
                    yp += self.w[f"w{i}"] * features[i-1]
            return yp

        return list(map(prediction, x))
