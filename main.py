from pathlib import Path
from zipfile import ZipFile

import torch
from torch import nn

from config import TRAIN_MODEL, checkpoint_path, get_model_config
from loaders import DatasetLoaders
from models import create_model, get_normalize
from validation import validate
from zip_reader import ZipDataset


def train_one_batch(model, images, labels, loss_function, optimizer):
    optimizer.zero_grad()

    scores = model(images)
    loss_before = loss_function(scores, labels)

    loss_before.backward()
    optimizer.step()

    return loss_before.item()


def train_one_epoch(model, loader, normalize, device, loss_function, optimizer):
    total_loss = 0.0
    total_images = 0

    for batch_number, (images, labels) in enumerate(loader, start=1):
        images = normalize(images).to(device)
        labels = labels.to(device)
        loss = train_one_batch(model, images, labels, loss_function, optimizer)

        batch_size = len(labels)
        total_loss += loss * batch_size
        total_images += batch_size

        if batch_number % 100 == 0:
            print(f"Batch {batch_number}/{len(loader)}, average loss {total_loss / total_images:.4f}")

    return total_loss / total_images


def main():
    get_model_config(TRAIN_MODEL)
    print("trainig model:", TRAIN_MODEL)
    
    destination = checkpoint_path(TRAIN_MODEL)
    if destination.exists():
        print("checkpoint exists conflict:", destination)
        return

    zip_path = Path(__file__).resolve().parent.parent / "dataset.zip"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    normalize = get_normalize(TRAIN_MODEL)

    with ZipFile(zip_path) as archive:
        dataset = ZipDataset(archive)
        loaders = DatasetLoaders(dataset, batch_size=16, seed=42)
        print("training batches amount:", len(loaders.train))
        print("validation batches amount:", len(loaders.validation))

        model, layer = create_model(TRAIN_MODEL, len(dataset.classes), pretrained=True)
        model = model.to(device)
        print("running on::", device)

        loss_function = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.001)
        training_loss = train_one_epoch(
            model,
            loaders.train,
            normalize,
            device,
            loss_function,
            optimizer
        )

        print(f"avg training loss: {training_loss:.4f}")

        checkpoint = {
            "model_name": TRAIN_MODEL,
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "classes": dataset.classes,
        }

        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as file:
            torch.save(checkpoint, file)
        print("checkpoint saved:", destination)

        validate(model, loaders.validation, normalize, device, loss_function, dataset.classes)


if __name__ == "__main__":
    main()
