import argparse
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import Compose, Normalize, Resize, ToTensor


class VerifyImage:
    def __init__(self, checkpoint_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.classes = checkpoint["classes"]

        self.model = resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self.classes))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        settings = ResNet18_Weights.DEFAULT.transforms()
        self.transform = Compose([
            Resize((224, 224)),
            ToTensor(),
            Normalize(mean=settings.mean, std=settings.std),
        ])

    def predict(self, image_path):
        with Image.open(image_path) as image:
            pixels = self.transform(image.convert("RGB"))

        # Add a batch dimension for one image: [1, 3, 224, 224].
        batch = pixels.unsqueeze(0).to(self.device)
        with torch.no_grad():
            scores = self.model(batch)
            probabilities = scores.softmax(dim=1)
            index = scores.argmax(dim=1).item()

        return self.classes[index], probabilities[0, index].item()


def main():
    parser = argparse.ArgumentParser(description="Classify one image using ResNet-18.")
    parser.add_argument("image", type=Path, help="Path to the image file")
    args = parser.parse_args()

    project = Path(__file__).resolve().parent.parent
    checkpoint_path = project / "resnet18_epoch_1.pth"
    if not args.image.is_file():
        parser.error(f"Image file not found: {args.image}")

    try:
        classifier = VerifyImage(checkpoint_path)
        label, probability = classifier.predict(args.image)
    except OSError as error:
        parser.error(str(error))

    print(f"Prediction: {label} ({probability:.2%})")


if __name__ == "__main__":
    main()
