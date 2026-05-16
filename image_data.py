# import libraries
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
from PIL import ImageFile

# Prevent crash from corrupted images
ImageFile.LOAD_TRUNCATED_IMAGES = True

# speed optimization
torch.backends.cudnn.benchmark = True

# DATA TRANSFORMS
data_transform = {
    'train': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ]),
    'test': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
}

# DATASET PATH 
data_dir = "TomatoDataset"

# confirm path
print("Dataset path exists:", os.path.exists(data_dir))

# LOAD DATASET
full_dataset = datasets.ImageFolder(
    data_dir, transform=data_transform['train']
)

print("Detected Classes:", full_dataset.classes)

# SPLIT DATASET
train_size = int(0.7 * len(full_dataset))
val_size = int(0.2 * len(full_dataset))
test_size = len(full_dataset) - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(
    full_dataset, [train_size, val_size, test_size]
)

# assign transforms
train_dataset.dataset.transform = data_transform['train']
val_dataset.dataset.transform = data_transform['val']
test_dataset.dataset.transform = data_transform['test']

# DATALOADERS
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

# LOAD MODEL
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# freeze layers
for param in model.parameters():
    param.requires_grad = False

# unfreeze last block
for name, param in model.named_parameters():
    if "layer4" in name:
        param.requires_grad = True

# final layer
num_classes = len(full_dataset.classes)
model.fc = nn.Linear(model.fc.in_features, num_classes)

# DEVICE
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print("Using device:", device)

# LOSS & OPTIMIZER
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=0.0005
)

# TRAINING
EPOCHS = 10

for epoch in range(EPOCHS):
    model.train()
    running_loss, correct, total = 0, 0, 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)

        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_acc = correct / total
    train_loss = running_loss / len(train_loader)

    # VALIDATION
    model.eval()
    val_correct, val_total = 0, 0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

    val_acc = val_correct / val_total

    print(f"""
Epoch {epoch+1}/{EPOCHS}
Train Loss: {train_loss:.4f}
Train Accuracy: {train_acc:.2f}
Validation Accuracy: {val_acc:.2f}
""")

# SAVE MODEL
torch.save(model.state_dict(), "tomato_disease_model.pth")
print("Model saved successfully!")