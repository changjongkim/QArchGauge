import os

import numpy as np
from sklearn.datasets import load_digits

import paths


def main():
    digits = load_digits()
    os.makedirs(paths.DATASETS, exist_ok=True)
    np.savez(paths.DIGITS, data=digits.data, target=digits.target)
    print(paths.DIGITS, digits.data.shape)


if __name__ == "__main__":
    main()
