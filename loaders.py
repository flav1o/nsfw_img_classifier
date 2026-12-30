from random import Random

from torch.utils.data import DataLoader, Subset


class DatasetLoaders:
    def __init__(self, dataset, batch_size=16, seed=42):
        train_indices, validation_indices = self._split_indices(dataset, seed)

        train_dataset = Subset(dataset, train_indices)
        validation_dataset = Subset(dataset, validation_indices)

        print("training amount:", len(train_dataset))
        print("validation amount:", len(validation_dataset))

        self.train = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
        )

        self.validation = DataLoader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
        )

    def _split_indices(self, dataset, seed):
        rng = Random(seed)
        train_indices = []
        validation_indices = []

        for label, name in enumerate(dataset.classes):
            indices = []

            for index, sample in enumerate(dataset.samples):
                filename, image_label = sample

                if image_label == label:
                    indices.append(index)

            if len(indices) < 2:
                raise ValueError(f"Need at least two images in the {name} folder.")

            rng.shuffle(indices)
            split = len(indices) * 80 // 100

            train_indices.extend(indices[:split])
            validation_indices.extend(indices[split:])

            print(name, "training:", split, "validation:", len(indices) - split)

        return train_indices, validation_indices