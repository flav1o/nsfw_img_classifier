import torch


def validate(model, loader, normalize, device, loss_function, classes):
    model.eval()

    total_loss = 0.0
    total_images = 0
    correct = 0

    sexy = classes.index("sexy")
    porn = classes.index("porn")

    sexy_total = 0
    porn_total = 0
    sexy_as_porn = 0
    porn_as_sexy = 0

    with torch.no_grad():
        for images, labels in loader:
            images = normalize(images).to(device)
            labels = labels.to(device)
            scores = model(images)
            loss = loss_function(scores, labels)
            predictions = scores.argmax(dim=1)

            total_loss += loss.item() * len(labels)
            total_images += len(labels)
            correct += (predictions == labels).sum().item()

            for actual, predicted in zip(labels.tolist(), predictions.tolist()):
                if actual == sexy:
                    sexy_total += 1
                    if predicted == porn:
                        sexy_as_porn += 1
                elif actual == porn:
                    porn_total += 1
                    if predicted == sexy:
                        porn_as_sexy += 1

    print(f"validation loss: {total_loss / total_images:.4f}")
    print(f"validation accuracy: {correct}/{total_images} ({correct / total_images:.2%})")
    print(f"wrong sexy as porn: {sexy_as_porn}/{sexy_total} ({sexy_as_porn / sexy_total:.2%})")
    print(f"wrong porn as sexy: {porn_as_sexy}/{porn_total} ({porn_as_sexy / porn_total:.2%})")
