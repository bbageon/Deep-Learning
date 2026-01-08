import os
import pandas as pd
from PIL import Image
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, f1_score


# ========================
# Dataset
# ========================
class RetinaMultiLabelDataset(Dataset):
    def __init__(self, csv_file, image_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.image_dir, row.iloc[0])
        img = Image.open(img_path).convert("RGB")
        labels = torch.tensor(row[1:].values.astype("float32"))
        if self.transform:
            img = self.transform(img)
        return img, labels


# ========================
# Build model
# ========================
def build_model(backbone="resnet18", num_classes=3, pretrained=True):
    if backbone == "resnet18":
        model = models.resnet18(pretrained=pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif backbone == "efficientnet":
        model = models.efficientnet_b0(pretrained=pretrained)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError("Unsupported backbone")
    return model


# ========================
# Task 2.1: Focal Loss
# ========================
class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1 - probs) * (1 - targets)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()


# ========================
# Train / Eval
# ========================
def train_one_backbone(
    backbone,
    task,  # task1_1 | task1_2 | task1_3 | task2_1 | task2_2
    train_csv,
    val_csv,
    test_csv,
    train_image_dir,
    val_image_dir,
    test_image_dir,
    epochs=20,
    batch_size=32,
    lr=1e-4,
    img_size=256,
    save_dir="checkpoints",
    pretrained_backbone=None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    # datasets
    train_ds = RetinaMultiLabelDataset(train_csv, train_image_dir, transform)
    val_ds = RetinaMultiLabelDataset(val_csv, val_image_dir, transform)
    test_ds = RetinaMultiLabelDataset(test_csv, test_image_dir, transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # ========================
    # Class-balanced weights (Task 2.2)
    # ========================
    labels_df = pd.read_csv(train_csv)
    labels = labels_df.iloc[:, 1:].values  # DR, G, AMD
    pos_counts = labels.sum(axis=0)
    neg_counts = len(labels) - pos_counts
    pos_weight = torch.tensor(
        neg_counts / (pos_counts + 1e-6),
        dtype=torch.float32,
    ).to(device)

    print("Positive samples:", pos_counts)
    print("Pos weight:", pos_weight)

    # model
    model = build_model(backbone, pretrained=True).to(device)

    if pretrained_backbone is not None:
        model.load_state_dict(torch.load(pretrained_backbone, map_location="cpu"))

    # ========================
    # Task-specific fine-tuning
    # ========================
    if task == "task1_1":
        for p in model.parameters():
            p.requires_grad = False

    elif task == "task1_2":
        for name, p in model.named_parameters():
            p.requires_grad = "fc" in name or "classifier" in name

    else:
        for p in model.parameters():
            p.requires_grad = True

    # ========================
    # Training
    # ========================
    if task != "task1_1":

        if task == "task2_1":
            criterion = FocalLoss(alpha=1.0, gamma=2.0)
        elif task == "task2_2":
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            criterion = nn.BCEWithLogitsLoss()

        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr,
        )

        best_val_loss = float("inf")
        os.makedirs(save_dir, exist_ok=True)
        ckpt_path = os.path.join(save_dir, f"{task}_{backbone}.pt")

        for epoch in range(epochs):
            model.train()
            train_loss = 0

            for imgs, labels in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                optimizer.zero_grad()
                loss = criterion(model(imgs), labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * imgs.size(0)

            train_loss /= len(train_loader.dataset)

            model.eval()
            val_loss = 0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    val_loss += criterion(model(imgs), labels).item() * imgs.size(0)

            val_loss /= len(val_loader.dataset)

            print(
                f"[{task} | {backbone}] Epoch {epoch+1}/{epochs} "
                f"Train {train_loss:.4f} | Val {val_loss:.4f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), ckpt_path)

        model.load_state_dict(torch.load(ckpt_path, map_location=device))

    # ========================
    # Testing
    # ========================
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            preds = (torch.sigmoid(model(imgs)) > 0.5).int().cpu().numpy()
            y_true.extend(labels.numpy())
            y_pred.extend(preds)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    print(f"\n===== {task} Results [{backbone}] =====")
    for i, name in enumerate(["DR", "Glaucoma", "AMD"]):
        print(
            f"{name} | Acc {accuracy_score(y_true[:, i], y_pred[:, i]):.4f} "
            f"| F1 {f1_score(y_true[:, i], y_pred[:, i], zero_division=0):.4f}"
        )


# ========================
# Main
# ========================
if __name__ == "__main__":
    BASE_DIR = (
        "/Users/bbageon/Desktop/projects/DeepLearning_Final/final_project_resources"
    )

    TASK = "task2_2"  # task1_1 | task1_2 | task1_3 | task2_1 | task2_2

    train_one_backbone(
        backbone="resnet18",
        task=TASK,
        train_csv=os.path.join(BASE_DIR, "train.csv"),
        val_csv=os.path.join(BASE_DIR, "val.csv"),
        test_csv=os.path.join(BASE_DIR, "offsite_test.csv"),
        train_image_dir=os.path.join(BASE_DIR, "images/train"),
        val_image_dir=os.path.join(BASE_DIR, "images/val"),
        test_image_dir=os.path.join(BASE_DIR, "images/offsite_test"),
        epochs=20,
        batch_size=32,
        lr=1e-5,
        pretrained_backbone=os.path.join(
            BASE_DIR, "pretrained_backbone/ckpt_resnet18_ep50.pt"
        ),
    )
