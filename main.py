from pathlib import Path
from zipfile import ZipFile

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import Normalize

from loaders import DatasetLoaders
from validation import validate
from zip_reader import ZipDataset


def create_model(weights, num_classes):
    model = resnet18(weights=weights)

    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    # keep the pretrained layers' running statistics fixed.
    model.eval()
    model.fc.train()

    return model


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
    zip_path = Path(__file__).resolve().parent.parent / "dataset.zip"
  
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  
    weights = ResNet18_Weights.DEFAULT
    preprocess = weights.transforms()
    normalize = Normalize(mean=preprocess.mean, std=preprocess.std)

    with ZipFile(zip_path) as archive:
        dataset = ZipDataset(archive)
        loaders = DatasetLoaders(dataset, batch_size=16, seed=42)
        print("training batches amount:", len(loaders.train))
        print("validation batches amount:", len(loaders.validation))

        model = create_model(weights, num_classes=len(dataset.classes))
        model = model.to(device)
        print("running on::", device)

        loss_function = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.fc.parameters(), lr=0.001)
        training_loss = train_one_epoch(
            model, 
            loaders.train, 
            normalize, 
            device, 
            loss_function, 
            optimizer
        )
        
        print(f"avg training loss: {training_loss:.4f}")

        checkpoint_path = zip_path.parent / "resnet18_epoch_1.pth"
        checkpoint = {
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "classes": dataset.classes,
        }

        torch.save(checkpoint, checkpoint_path)
        print("checkpoint saved")

        validate(model, loaders.validation, normalize, device, loss_function, dataset.classes)


if __name__ == "__main__":
    main()
