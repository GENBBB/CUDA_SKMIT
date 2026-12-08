import sys

import numpy as np

from solio import read_solution


def main():
    _, _, w0 = read_solution(sys.argv[1])
    for path in sys.argv[2:]:
        _, _, w = read_solution(path)
        print(f"{path}: ‖w − w_ref‖_C = {np.abs(w - w0).max():.3e}")


if __name__ == "__main__":
    main()
