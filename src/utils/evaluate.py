# utils/evaluate.py
import torch

def evaluate(model, dataloader, device):
    """
    Évalue un modèle PyTorch sur un DataLoader.

    Args:
        model : modèle PyTorch déjà chargé et sur le device
        dataloader : DataLoader PyTorch (test ou validation)
        device : "cpu", "cuda" ou "mps"

    Returns :
        accuracy : float, fraction de bonnes prédictions
    """
    model.eval()  # mode évaluation
    correct = 0
    total = 0

    with torch.no_grad():  # pas de calcul de gradient
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)  # classe prédite

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total
    return accuracy