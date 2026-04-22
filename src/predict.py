# src/predict.py

import torch
from PIL import Image
from torchvision import transforms
from model import MyModel

# load model
model = MyModel()
model.load_state_dict(torch.load("models/model.pth"))
model.eval()

def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])
    
    image = transform(image).unsqueeze(0)
    
    with torch.no_grad():
        output = model(image)
        pred = torch.argmax(output, 1).item()
    
    return "Cancer" if pred == 1 else "No Cancer"