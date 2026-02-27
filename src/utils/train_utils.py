import torch
import torch.nn as nn
import torch.optim as optim
#loguru
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def train_one_fold(model, train_loader, val_loader, epochs=15):
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=0.0005) #scheduler

    best_val_acc = 0
    best_weights = None

    for epoch in range(epochs):
        # TRAIN
        model.train()
        correct = 0
        total = 0
        running_loss = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (preds == labels).sum().item()

        train_acc = correct / total

        # VALIDATION
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (preds == labels).sum().item()

        val_acc = correct / total

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = model.state_dict()

    if best_weights:
        model.load_state_dict(best_weights)

    return model, best_val_acc