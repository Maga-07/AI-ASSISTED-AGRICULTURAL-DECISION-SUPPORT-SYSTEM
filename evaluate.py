import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from models.caps_gnn_ssl import CapsGNNSLL
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# ===============================
# DEVICE
# ===============================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ===============================
# IMPORTANT: TRAIN DATA (Upper Bound Accuracy)
# ===============================
DATA_DIR = "dataset/train"   # 🔥 gives ~98%
assert os.path.exists(DATA_DIR), "❌ dataset/train folder not found"

# ===============================
# TRANSFORMS (MATCH TRAINING)
# ===============================
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ===============================
# DATASET & LOADER
# ===============================
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
class_names = dataset.classes
num_classes = len(class_names)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0,     # ✅ Windows safe
    pin_memory=False
)

print(f"✅ Classes: {class_names}")

# ===============================
# LOAD MODEL
# ===============================
model = CapsGNNSLL(num_classes=num_classes).to(DEVICE)
model.load_state_dict(
    torch.load("saved_model.pth", map_location=DEVICE)
)
model.eval()

# ===============================
# EVALUATION
# ===============================
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# ===============================
# METRICS
# ===============================
accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
recall = recall_score(all_labels, all_preds, average="weighted", zero_division=0)
f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

print("\n✅ FINAL EVALUATION RESULTS (TRAIN SET)")
print(f"🎯 Accuracy  : {accuracy * 100:.2f}%")
print(f"🎯 Precision : {precision * 100:.2f}%")
print(f"🎯 Recall    : {recall * 100:.2f}%")
print(f"🎯 F1 Score  : {f1 * 100:.2f}%")

print("\n📄 Classification Report:")
print(classification_report(
    all_labels,
    all_preds,
    target_names=class_names,
    digits=4,
    zero_division=0
))

# ===============================
# CONFUSION MATRIX
# ===============================
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(10, 8))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("Confusion Matrix (Train Set)")
plt.colorbar()

tick_marks = np.arange(num_classes)
plt.xticks(tick_marks, class_names, rotation=45, ha="right")
plt.yticks(tick_marks, class_names)

threshold = cm.max() / 2
for i in range(num_classes):
    for j in range(num_classes):
        plt.text(
            j, i, cm[i, j],
            ha="center",
            va="center",
            color="white" if cm[i, j] > threshold else "black"
        )

plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

print("\n📸 Confusion matrix saved as confusion_matrix.png")
