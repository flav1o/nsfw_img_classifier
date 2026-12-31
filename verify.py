import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor

from config import MODEL_CONFIGS
from models import get_normalize, load_model


class VerifyImage:
    def __init__(self, name):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.classes, _ = load_model(name, self.device)
        self.transform = Compose([
            Resize((224, 224)),
            ToTensor(),
            get_normalize(name),
        ])

    def predict(self, image_path):
        with Image.open(image_path) as image:
            pixels = self.transform(image.convert("RGB"))

        batch = pixels.unsqueeze(0).to(self.device)
        with torch.no_grad():
            scores = self.model(batch)
            probabilities = scores.softmax(dim=1)
            index = scores.argmax(dim=1).item()

        return self.classes[index], probabilities[0, index].item()


def main():
    parser = argparse.ArgumentParser(description="Classify one image.")
    parser.add_argument("image", type=Path, help="Path to the image file")
    parser.add_argument("--model", choices=MODEL_CONFIGS, default="resnet18")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image file not found: {args.image}")

    try:
        classifier = VerifyImage(args.model)
        label, probability = classifier.predict(args.image)
    except OSError as error:
        parser.error(str(error))

    print(f"Prediction: {label} ({probability:.2%})")


if __name__ == "__main__":
    main()
