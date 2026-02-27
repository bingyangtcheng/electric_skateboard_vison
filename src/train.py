import os
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import StratifiedKFold, train_test_split
import numpy as np

from models.resnet_model import create_model
from utils.train_utils import train_one_fold

from utils.evaluate import evaluate  # nouvelle fonction pour évaluer sur test set

best_acc = 0.0
best_model_path = "models_saved/best_model.pth"

os.makedirs("models", exist_ok=True)
os.makedirs("models_saved", exist_ok=True)

# Augmentation (important avec petit dataset)
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Charger le dataset complet sans transformations (on applique transform plus tard)
dataset = datasets.ImageFolder("data")
targets = np.array(dataset.targets)

print("Classes :", dataset.classes)
print("Nombre d'images :", len(dataset))

# ===== Split train / test (20 % test) =====
indices = np.arange(len(dataset))
train_idx, test_idx = train_test_split(
    indices,
    test_size=0.2,
    stratify=targets,
    random_state=42
)

train_targets = targets[train_idx]
test_targets = targets[test_idx]

test_subset = Subset(dataset, test_idx)
test_subset.dataset.transform = val_transforms
test_loader = DataLoader(test_subset, batch_size=16, shuffle=False)

# ===== Cross-validation sur train set =====
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

fold_results = []

for fold, (train_fold_idx, val_fold_idx) in enumerate(skf.split(train_idx, train_targets)):
    print(f"\n===== FOLD {fold+1} =====")

    # Indices relatifs à train_idx
    train_indices = train_idx[train_fold_idx]
    val_indices = train_idx[val_fold_idx]

    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)

    # appliquer transformations
    train_subset.dataset.transform = train_transforms
    val_subset.dataset.transform = val_transforms

    train_loader = DataLoader(train_subset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=16, shuffle=False)

    model = create_model(num_classes=2)

    model, val_acc = train_one_fold(
        model,
        train_loader,
        val_loader,
        epochs=15
    )

    fold_results.append(val_acc)

    # sauvegarde du modèle du fold
    fold_path = f"models_saved/model_fold_{fold+1}.pth"
    torch.save(model.state_dict(), fold_path)

    # sauvegarde du meilleur modèle global
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), best_model_path)
        print("✅ Nouveau meilleur modèle sauvegardé")

    print(f"Fold accuracy: {val_acc:.3f}")

# ===== Évaluation finale sur test set =====
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
best_model = create_model(num_classes=2)
best_model.load_state_dict(torch.load(best_model_path, map_location=device))
best_model.to(device)

test_acc = evaluate(best_model, test_loader, device)
print("\nRésultats cross-validation")
print(f"Accuracy moyenne folds : {np.mean(fold_results):.3f}")
print(f"Meilleur modèle : {best_model_path} | Acc val = {best_acc:.3f}")
print(f"Accuracy finale sur test set : {test_acc:.3f}")