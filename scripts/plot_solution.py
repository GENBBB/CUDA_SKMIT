import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from check import gamma_points
from solio import in_domain, read_solution


def main():
    src, dst = sys.argv[1], sys.argv[2]
    x, y, w = read_solution(src)
    X, Y = np.meshgrid(x, y, indexing="ij")
    gx, gy = gamma_points()
    inside = in_domain(X, Y)
    fig, ax = plt.subplots(figsize=(5, 6))
    cs = ax.pcolormesh(X, Y, w, shading="gouraud", cmap="viridis",
                       vmin=w[inside].min(), vmax=w[inside].max())
    cs.set_clip_path(Polygon(np.c_[gx, gy], closed=True, transform=ax.transData))
    ax.plot(gx, gy, "k-", lw=0.8)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"u(x, y), сетка {len(x)-1}×{len(y)-1}")
    fig.colorbar(cs, ax=ax)
    fig.tight_layout()
    fig.savefig(dst, dpi=150)


if __name__ == "__main__":
    main()
