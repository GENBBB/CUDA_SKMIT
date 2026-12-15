import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import RegularGridInterpolator

from solio import phi, read_solution

NQ = 400


def cell_fraction(xc, yc, h1, h2):
    t = (np.arange(NQ) + 0.5) / NQ - 0.5
    xs = xc[:, None] + h1 * t[None, :]
    gx = np.where((xs > 1) & (xs < 3), 0.5 * np.sqrt(np.maximum(xs * xs - 1, 0)), 0.0)
    ya, yb = (yc - 0.5 * h2)[:, None], (yc + 0.5 * h2)[:, None]
    width = np.clip(np.minimum(yb, gx) - np.maximum(ya, -gx), 0, None)
    return width.mean(axis=1) / h2


def direct_solve(x, y):
    M, N = len(x) - 1, len(y) - 1
    h1, h2 = x[1] - x[0], y[1] - y[0]
    eps2 = max(h1, h2) ** 4
    X, Y = np.meshgrid(x[1:-1], y[1:-1], indexing="ij")
    frac = cell_fraction(X.ravel(), Y.ravel(), h1, h2).reshape(X.shape)
    Q = (1 - frac) / eps2
    Bm = frac + Q * phi(X, Y)
    Bm[0, :] += phi(x[0], y[1:-1]) / h1**2
    Bm[-1, :] += phi(x[-1], y[1:-1]) / h1**2
    Bm[:, 0] += phi(x[1:-1], y[0]) / h2**2
    Bm[:, -1] += phi(x[1:-1], y[-1]) / h2**2
    L1 = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(M - 1, M - 1)) / h1**2
    L2 = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(N - 1, N - 1)) / h2**2
    A = sp.kron(L1, sp.eye(N - 1)) + sp.kron(sp.eye(M - 1), L2) + sp.diags(Q.ravel())
    return spla.spsolve(A.tocsc(), Bm.ravel()).reshape(M - 1, N - 1)


def gamma_points(n=2000):
    s = np.linspace(-1, 1, n)
    xa = np.cosh(np.arccosh(3) * s)
    arc_x, arc_y = xa, np.sign(s) * 0.5 * np.sqrt(xa * xa - 1)
    seg_y = np.linspace(-np.sqrt(2), np.sqrt(2), n // 2)
    return np.concatenate([arc_x, np.full_like(seg_y, 3.0)]), np.concatenate([arc_y, seg_y])


def main():
    for path in sys.argv[1:]:
        x, y, w = read_solution(path)
        wd = direct_solve(x, y)
        dC = np.abs(w[1:-1, 1:-1] - wd).max()
        gx, gy = gamma_points()
        wg = RegularGridInterpolator((x, y), w)(np.c_[gx, gy])
        eg = np.abs(wg - phi(gx, gy)).max()
        h = max(x[1] - x[0], y[1] - y[0])
        print(f"{path}: M={len(x)-1} N={len(y)-1}  ‖w−w_direct‖_C={dC:.3e}  "
              f"max|w−φ| на γ={eg:.3e}  ε=h²={h*h:.3e}")


if __name__ == "__main__":
    main()
