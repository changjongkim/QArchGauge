import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

import paths
from cifar_features import load_split, ridge_classifier


def spatial_pool_6x6(images):
    image_tensor = images.reshape(-1, 32, 32, 3)
    edges = np.rint(np.linspace(0, 32, 7)).astype(np.int64)
    pooled = np.empty((images.shape[0], 6, 6, 3), dtype=np.float64)
    for row in range(6):
        for column in range(6):
            patch = image_tensor[
                :,
                edges[row] : edges[row + 1],
                edges[column] : edges[column + 1],
                :,
            ]
            pooled[:, row, column, :] = patch.mean(axis=(1, 2))
    return pooled.reshape(images.shape[0], 108)


def run_control(name, transform, train_x, train_y, test_x, test_y, ridge):
    started = time.perf_counter()
    train_features, test_features, transform_metadata = transform(train_x, test_x)
    transform_sec = time.perf_counter() - started
    classifier = ridge_classifier(
        train_features, train_y, test_features, test_y, ridge
    )
    return {
        "name": name,
        "feature_count": int(train_features.shape[1]),
        "feature_transform_runtime_sec": transform_sec,
        "ridge_head_parameters": int((train_features.shape[1] + 1) * 10),
        "total_compute_runtime_sec": transform_sec + classifier["runtime_sec"],
        "transform": transform_metadata,
        "classifier": classifier,
    }


def pooled_transform(train_x, test_x):
    return spatial_pool_6x6(train_x), spatial_pool_6x6(test_x), {
        "method": "fixed_spatial_average_pool_6x6_rgb",
        "trainable_feature_parameters": 0,
    }


def pca_transform(train_x, test_x, seed):
    model = PCA(
        n_components=108,
        svd_solver="randomized",
        iterated_power=3,
        random_state=seed,
    )
    train_features = model.fit_transform(train_x)
    test_features = model.transform(test_x)
    return train_features, test_features, {
        "method": "pca_108_randomized_svd",
        "trainable_feature_parameters": int(108 * train_x.shape[1] + 108),
        "explained_variance_ratio_sum": float(model.explained_variance_ratio_.sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--ridge", type=float, default=1.0e-2)
    args = parser.parse_args()

    root = Path(paths.CIFAR10)
    data = (*load_split(root, "train", args.train_limit), *load_split(root, "test", args.test_limit))
    controls = [
        run_control("pooled pixels", pooled_transform, *data, args.ridge),
        run_control("PCA", lambda train, test: pca_transform(train, test, args.seed), *data, args.ridge),
    ]
    path = os.path.join(paths.RESULTS, "04_quality_recovery", "cifar_controls.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(controls, handle, indent=2)
    for control in controls:
        print("{}: accuracy {:.4f}, runtime {:.2f} s".format(
            control["name"], control["classifier"]["test_accuracy"], control["total_compute_runtime_sec"]))


if __name__ == "__main__":
    main()
