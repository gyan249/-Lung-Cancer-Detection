# Training script for lung cancer detection model
# Import necessary libraries
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from model import LungCancerModel
from dataset import LungCancerDataset

def train_model():
    # Define model, dataset, dataloader, optimizer, loss
    model = LungCancerModel()
    dataset = LungCancerDataset('data/')
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # Training loop
    for epoch in range(10):
        for inputs, labels in dataloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        print(f'Epoch {epoch+1}, Loss: {loss.item()}')

    # Save model
    torch.save(model.state_dict(), 'models/model.pth')

if __name__ == '__main__':
    train_model()