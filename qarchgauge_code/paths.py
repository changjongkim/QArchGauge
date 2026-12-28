import os

CODE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(CODE)
DATA = os.path.join(REPO, "data")
ROOT = os.environ.get("QARCHGAUGE_ROOT", REPO)
RESULTS = os.path.join(ROOT, "results")
DATASETS = os.path.join(ROOT, "datasets")
DIGITS = os.path.join(DATASETS, "sklearn_digits.npz")
CIFAR10 = os.environ.get("QARCHGAUGE_CIFAR10", os.path.join(DATASETS, "cifar10"))
HAMILTONIANS = os.path.join(CODE, "workloads", "hamiltonians")
