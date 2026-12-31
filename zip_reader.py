from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import Resize, ToTensor


class ZipDataset(Dataset):
    classes = ("neutral", "sexy", "porn")

    def __init__(self, archive):
        self.archive = archive
        self.samples = []

        self.resize = Resize((224, 224))
        self.to_tensor = ToTensor()

        for name in archive.namelist():
            path = Path(name)
            folder = path.parent.name

            has_valid_parent = path.parent.parent.name == "nsfw_dataset_v1"
            has_valid_folder = folder in self.classes
            has_valid_suffix = path.suffix.lower() in {".jpg", ".jpeg"}

            if (
                has_valid_parent 
                and has_valid_folder 
                and has_valid_suffix
            ):
                label = self.classes.index(folder)
                self.samples.append((name, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        name, label = self.samples[index]

        with self.archive.open(name) as file, Image.open(file) as image:
            image_rgb = image.convert("RGB")
            resized = self.resize(image_rgb)
            pixels = self.to_tensor(resized)

        return pixels, label