import os

from torchvision.datasets import CIFAR10

import paths


def main():
    for split in ("train", "test"):
        dataset = CIFAR10(os.path.join(paths.DATASETS, "download"), train=split == "train", download=True)
        for name in dataset.classes:
            os.makedirs(os.path.join(paths.CIFAR10, split, name), exist_ok=True)
        for index, (image, label) in enumerate(dataset):
            image.save(os.path.join(paths.CIFAR10, split, dataset.classes[label], "{:05d}.png".format(index)))
        print(split, len(dataset))


if __name__ == "__main__":
    main()
