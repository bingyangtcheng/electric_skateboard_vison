import torch
from PIL import Image
from torchvision import transforms

from models.resnet_model import create_model

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

classes = ["tout_terrain", "ville"]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

model = create_model(num_classes=2)
model.load_state_dict(torch.load("models_saved/model_fold_4.pth", map_location=device))
model.to(device)
model.eval()

def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        pred = torch.argmax(probs, dim=1)

    return classes[pred.item()], probs[0][pred.item()].item()

image_path = "test.jpg"
prediction, confidence = predict(image_path)

print("Prediction :", prediction)
print("Confidence :", confidence)