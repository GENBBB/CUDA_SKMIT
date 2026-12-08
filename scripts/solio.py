import numpy as np


def read_solution(path):
    with open(path, "rb") as f:
        M, N = np.fromfile(f, dtype=np.int32, count=2)
        A1, B1, A2, B2 = np.fromfile(f, dtype=np.float64, count=4)
        w = np.fromfile(f, dtype=np.float64, count=(M + 1) * (N + 1)).reshape(M + 1, N + 1)
    x = np.linspace(A1, B1, M + 1)
    y = np.linspace(A2, B2, N + 1)
    return x, y, w


def in_domain(x, y):
    return (x > 1) & (x < 3) & (x * x - 4 * y * y > 1)


def phi(x, y):
    return np.sin(x + y)
