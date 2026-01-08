import os
import pandas as pd
from PIL import Image
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from sklearn.metrics import precision_score, recall_score, f1_score


# ========================
# Dataset (Training/Offsite)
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
# Dataset (Onsite Submission)
# ========================
class InferenceDataset(Dataset):
    def __init__(self, csv_file, image_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = self.data.iloc[idx, 0]
        img_path = os.path.join(self.image_dir, img_name)
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, img_name


# ========================
# Build Model & Load Checkpoint
# ========================
def build_model_and_load(backbone="resnet18", num_classes=3, ckpt_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if backbone == "resnet18":
        model = models.resnet18(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif backbone == "efficientnet":
        model = models.efficientnet_b0(pretrained=False)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError("Unsupported backbone")

    if ckpt_path and os.path.exists(ckpt_path):
        print(f"Loading pretrained backbone from {ckpt_path}...")
        state_dict = torch.load(ckpt_path, map_location=device)
        try:
            model.load_state_dict(state_dict)
        except Exception:
            print("Loaded with strict=False (Head mismatch expected)")
            model.load_state_dict(state_dict, strict=False)
    else:
        print("Warning: No checkpoint found. Training from scratch (Random Init).")

    return model


# ========================
# Onsite Submission
# ========================
def generate_submission(
    model, device, template_csv, image_dir, save_path, img_size=256, threshold=0.5
):
    print("\n[Step 3] Generating Onsite Submission for Kaggle...")

    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    test_ds = InferenceDataset(template_csv, image_dir, transform)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model.eval()
    ids, preds_list = [], []

    with torch.no_grad():
        for imgs, img_names in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = torch.sigmoid(outputs).cpu().numpy()
            preds = (probs > threshold).astype(int)

            ids.extend(img_names)
            preds_list.extend(preds)

    preds_array = np.array(preds_list)

    submission = pd.DataFrame(
        {"id": ids, "D": preds_array[:, 0], "G": preds_array[:, 1], "A": preds_array[:, 2]}
    )
    submission.to_csv(save_path, index=False)
    print(f"✅ Submission saved to: {save_path}")


# ========================
# Training Function (Frozen Backbone)
# ========================
def train_frozen_backbone(
    backbone,
    train_csv,
    val_csv,
    test_csv,
    onsite_template,
    train_image_dir,
    val_image_dir,
    test_image_dir,
    onsite_image_dir,
    submission_path,
    pretrained_path,
    epochs=20,
    batch_size=32,
    lr=1e-4,
    img_size=256,
    save_dir="checkpoints_task1_2",
    threshold=0.5,  # ⭐ offsite/onsite 모두 동일 threshold 사용
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_ds = RetinaMultiLabelDataset(train_csv, train_image_dir, transform)
    val_ds = RetinaMultiLabelDataset(val_csv, val_image_dir, transform)
    test_ds = RetinaMultiLabelDataset(test_csv, test_image_dir, transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = build_model_and_load(backbone, num_classes=3, ckpt_path=pretrained_path).to(device)

    # ========================
    # FREEZE BACKBONE
    # ========================
    print("\nFreezing backbone parameters...")
    for name, param in model.named_parameters():
        if backbone == "resnet18":
            if "fc" not in name:
                param.requires_grad = False
        elif backbone == "efficientnet":
            if "classifier" not in name:
                param.requires_grad = False

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, f"best_{backbone}.pt")
    best_val_loss = float("inf")

    print(f"Start Training Task 1.2 ({backbone})...")

    if os.path.exists(ckpt_path):
        print(f"✅ Found existing model at {ckpt_path}. Loading and skipping training...")
        state_dict = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
    else:
        print("🚀 No trained model found. Starting training...")
        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * imgs.size(0)
            train_loss /= len(train_loader.dataset)

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    outputs = model(imgs)
                    val_loss += criterion(outputs, labels).item() * imgs.size(0)
            val_loss /= len(val_loader.dataset)

            print(f"[{backbone}] Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), ckpt_path)
                print("  >>> Saved best model.")

    # ========================
    # Offsite Test (offline test) - Precision/Recall/F1
    # ========================
    print("\n[Step 2] Running Offsite Test (offline evaluation)...")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            probs = torch.sigmoid(model(imgs)).cpu().numpy()
            preds = (probs > threshold).astype(int)
            y_true.extend(labels.numpy())
            y_pred.extend(preds)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    disease_names = ["DR", "Glaucoma", "AMD"]

    print(f"\n===== Offsite Test Results ({backbone}) =====")
    total_f1 = 0.0
    for i, disease in enumerate(disease_names):
        p = precision_score(y_true[:, i], y_pred[:, i], zero_division=0)
        r = recall_score(y_true[:, i], y_pred[:, i], zero_division=0)
        f1 = f1_score(y_true[:, i], y_pred[:, i], zero_division=0)
        total_f1 += f1
        print(f"{disease} | Precision: {p:.4f} | Recall: {r:.4f} | F1: {f1:.4f}")

    print("--------------------------------")
    print(f"Average F1-score (3 diseases): {total_f1/3:.4f}")
    print("--------------------------------")

    # ========================
    # Onsite Submission
    # ========================
    generate_submission(model, device, onsite_template, onsite_image_dir, submission_path, threshold=threshold)


# ========================
# Main
# ========================
if __name__ == "__main__":
    # ✅ Windows BASE_DIR로 변경
    BASE_DIR = r"C:\Users\DSU\Desktop\DeepLearning_Final\final_project_resources"

    train_csv = os.path.join(BASE_DIR, "train.csv")
    val_csv = os.path.join(BASE_DIR, "val.csv")
    test_csv = os.path.join(BASE_DIR, "offsite_test.csv")
    onsite_template = os.path.join(BASE_DIR, "onsite_test_submission.csv")

    train_image_dir = os.path.join(BASE_DIR, "images", "train")
    val_image_dir = os.path.join(BASE_DIR, "images", "val")
    test_image_dir = os.path.join(BASE_DIR, "images", "offsite_test")
    onsite_image_dir = os.path.join(BASE_DIR, "images", "onsite_test")

    backbone_name = "efficientnet"
    pretrained_ckpt = os.path.join(BASE_DIR, "pretrained_backbone", "ckpt_efficientnet_ep50.pt")

    submission_file = f"{backbone_name}_task1-2_submission.csv"

    train_frozen_backbone(
        backbone=backbone_name,
        train_csv=train_csv,
        val_csv=val_csv,
        test_csv=test_csv,
        onsite_template=onsite_template,
        train_image_dir=train_image_dir,
        val_image_dir=val_image_dir,
        test_image_dir=test_image_dir,
        onsite_image_dir=onsite_image_dir,
        submission_path=submission_file,
        pretrained_path=pretrained_ckpt,
        epochs=50,
        batch_size=32,
        lr=1e-3,
        threshold=0.5,  # 필요하면 0.35로 바꿔서 실험 통일 가능
    )
