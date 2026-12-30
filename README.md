# NSFW image classifier

This classifier is part of a larger project that needs to detect NSFW content in images users send in messages.

It uses a pretrained ResNet-18 in PyTorch to classify each image as **neutral**, **s\*xy**, or **p\*\*n**. It makes one prediction for the whole image.

## First training run

The dataset contained 16,800 images, with 5,600 per class. Used 80% of each class for training and held out 20% for validation. After one epoch, the model correctly classified **2,822 of 3,360 validation images (83.99%)**.

| Metric | Result |
|---|---:|
| Average training loss | 0.5410 |
| Validation loss | 0.4316 |
| Validation accuracy | 83.99% |
