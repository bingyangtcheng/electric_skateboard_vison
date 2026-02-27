import torch.nn as nn
import torchvision.models as models

def create_model(num_classes=#TODO, freeze_backbone=#TODO):
    model = models.resnet18(weights="DEFAULT") # Charge le modèle avec des poids pré-entraînés

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

    return model