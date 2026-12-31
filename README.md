# NSFW image classifier

This PyTorch classifier gives each whole image one label: neutral, `s*xy` or `p**n`. A message gets flagged when either NSFW label has the highest score.

## ResNet-18 vs. ConvNeXt Small

**ConvNeXt Small missed 57 fewer NSFW images and flagged 25 more neutral images** on the same validation split. It caught 98.04% of NSFW images, compared with 95.49% for ResNet-18.

Both models started with pretrained ImageNet weights. Only the final layer trained for one epoch on 13,440 images. The validation split used seed 42 and included 1,120 images per class. Each model saw the entire frame resized to 224 x 224.

| Validation metric | ResNet-18 | ConvNeXt Small |
|---|---:|---:|
| Loss | 0.4488 | 0.4104 |
| Three-class accuracy | 2,789 / 3,360 (83.01%) | 2,951 / 3,360 (87.83%) |
| Sexy predicted as neutral | 65 / 1,120 (5.80%) | 21 / 1,120 (1.88%) |
| Porn predicted as neutral | 36 / 1,120 (3.21%) | 23 / 1,120 (2.05%) |
| Total NSFW misses | 101 | 44 |
| NSFW recall | 2,139 / 2,240 (95.49%) | 2,196 / 2,240 (98.04%) |
| Neutral false alarms | 133 / 1,120 (11.88%) | 158 / 1,120 (14.11%) |

Three-class accuracy requires the exact label. NSFW recall counts either NSFW prediction as a catch. The two models mixed up the NSFW labels 337 times for ResNet-18 and 207 times for ConvNeXt Small.

### Confusion matrices

Rows are the dataset labels. Columns are the highest-scoring predictions. Each row totals 1,120 images.

| Model | Actual | neutral | sexy | porn |
|---|---|---:|---:|---:|
| ResNet-18 | neutral | 987 | 70 | 63 |
| ResNet-18 | sexy | 65 | 814 | 241 |
| ResNet-18 | porn | 36 | 96 | 988 |
| ConvNeXt Small | neutral | 962 | 95 | 63 |
| ConvNeXt Small | sexy | 21 | 1,002 | 97 |
| ConvNeXt Small | porn | 23 | 110 | 987 |

## Running the project

From `code/` in WSL, activate the environment and replace the example path with an image path.

```bash
source .venv/bin/activate
python verify.py --model resnet18 "/path/to/image.jpg"
python verify.py --model convnext_small "/path/to/image.jpg"
```
