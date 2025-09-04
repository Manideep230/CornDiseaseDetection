import torch
from torchvision import transforms, models
from PIL import Image

# ✅ Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Same transforms as training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ✅ Class names (order must match training dataset)
class_names = ['Blight', 'Common_Rust', 'Gray_Leaf_Spot', 'Healthy']

# ✅ Load trained model
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
num_features = model.fc.in_features
model.fc = torch.nn.Linear(num_features, len(class_names))
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.to(device)
model.eval()

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        _, preds = torch.max(outputs, 1)

    print(f"Prediction for {image_path} ➝ {class_names[preds.item()]}")

# 🔍 Example usage (replace path with any leaf image you want to test)
predict_image("test_image2.jpeg")
