import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from models.caps_gnn_ssl import CapsGNNSLL
from tqdm import tqdm
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "dataset/train"
BATCH_SIZE = 32
EPOCHS = 25
LR = 3e-4

def main():
    print("Using device:", DEVICE)

    transform = transforms.Compose([
        transforms.Resize((160, 160)),  # 🔥 smaller = faster
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    num_classes = len(dataset.classes)
    print(f"✅ Detected {num_classes} classes")

    with open("class_names.json", "w") as f:
        json.dump(dataset.classes, f)
    print("💾 class_names.json saved")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    model = CapsGNNSLL(num_classes).to(DEVICE)

    # 🔒 Freeze backbone
    for p in model.backbone.parameters():
        p.requires_grad = False

    labels = [y for _, y in dataset.samples]
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(labels),
        y=labels
    )
    weights = torch.tensor(weights, dtype=torch.float).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.classifier.parameters(), lr=LR)

    best_acc = 0

    print("🔥 Training Started")

    for epoch in range(EPOCHS):
        model.train()
        correct, total = 0, 0

        # 🔓 Unfreeze backbone later
        if epoch == 5:
            print("🔓 Unfreezing backbone")
            for p in model.backbone.parameters():
                p.requires_grad = True
            optimizer = optim.Adam(model.parameters(), lr=LR / 10)

        loop = tqdm(loader, desc=f"Epoch [{epoch+1}/{EPOCHS}]")

        for imgs, labels in loop:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

            preds = out.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            loop.set_postfix(acc=100 * correct / total)

        acc = 100 * correct / total
        print(f"✅ Epoch {epoch+1} Accuracy: {acc:.2f}%")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "saved_model.pth")
            print("🏆 Best model saved")

    print("\n🔥 Best Training Accuracy:", f"{best_acc:.2f}%")

if __name__ == "__main__":
    main()
