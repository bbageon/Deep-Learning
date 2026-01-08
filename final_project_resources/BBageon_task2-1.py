import os
import pandas as pd
from PIL import Image
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# ⭐ 상세 리포트를 위해 classification_report 추가
from sklearn.metrics import f1_score, classification_report

# ========================
# 1. Dataset (기본 유지)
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
        try:
            img = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
            # 혹시 파일이 없을 경우를 대비해 빈 이미지 생성 (에러 방지용)
            print(f"⚠️ Warning: Image not found {img_path}")
            img = Image.new('RGB', (256, 256))
            
        labels = torch.tensor(row[1:].values.astype("float32"))
        if self.transform:
            img = self.transform(img)
        return img, labels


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
        try:
            img = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
            img = Image.new('RGB', (256, 256))
            
        if self.transform:
            img = self.transform(img)
        return img, img_name


# ========================
# 2. Focal Loss (가중치 리스트 지원)
# ========================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        pt = torch.exp(-bce_loss)
        focal_loss = (1 - pt) ** self.gamma * bce_loss

        if self.alpha is not None:
            if isinstance(self.alpha, torch.Tensor):
                self.alpha = self.alpha.to(inputs.device)
            focal_loss = self.alpha * focal_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


# ========================
# 3. Model Setup
# ========================
def build_model_and_load(backbone="resnet18", num_classes=3, ckpt_path=None):
    # weights=None 옵션 추가 (최신 버전 경고 방지)
    if backbone == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif backbone == "efficientnet":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    if ckpt_path and os.path.exists(ckpt_path):
        print(f"Loading pretrained backbone from {ckpt_path}...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        state_dict = torch.load(ckpt_path, map_location=device)
        
        # 가중치 로드 시도 (fc 레이어 크기 불일치 대비)
        try:
            model.load_state_dict(state_dict)
        except RuntimeError:
            print("⚠️ Size mismatch detected. Loading weights with strict=False...")
            # fc 레이어 제거 후 로드
            if 'fc.weight' in state_dict: del state_dict['fc.weight']
            if 'fc.bias' in state_dict: del state_dict['fc.bias']
            if 'classifier.1.weight' in state_dict: del state_dict['classifier.1.weight']
            if 'classifier.1.bias' in state_dict: del state_dict['classifier.1.bias']
            
            model.load_state_dict(state_dict, strict=False)
    else:
        print("Warning: No checkpoint found. Using Random Init.")
    return model


def generate_submission(
    model, device, template_csv, image_dir, save_path, img_size=256
):
    print(f"\n[Step 3] Generating Onsite Submission for Task 2.1...")
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    test_ds = InferenceDataset(template_csv, image_dir, transform)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model.eval()
    ids, preds_list = [], []
    with torch.no_grad():
        for imgs, img_names in test_loader:
            imgs = imgs.to(device)
            preds = (torch.sigmoid(model(imgs)) > 0.35).int().cpu().numpy()
            ids.extend(img_names)
            preds_list.extend(preds)

    preds_array = np.array(preds_list)
    submission = pd.DataFrame({
        "id": ids,
        "D": preds_array[:, 0],
        "G": preds_array[:, 1],
        "A": preds_array[:, 2],
    })
    submission.to_csv(save_path, index=False)
    print(f"✅ Submission saved to: {save_path}")


# ========================
# 4. Training Function (Focal Loss)
# ========================
def train_focal_loss(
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
    epochs=50,
    batch_size=32,
    lr=1e-5,
    img_size=256,
    save_dir="checkpoints_task2_1",
):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    # Augmentation
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = RetinaMultiLabelDataset(train_csv, train_image_dir, train_transform)
    val_ds = RetinaMultiLabelDataset(val_csv, val_image_dir, eval_transform)
    test_ds = RetinaMultiLabelDataset(test_csv, test_image_dir, eval_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = build_model_and_load(backbone, num_classes=3, ckpt_path=pretrained_path).to(device)

    print(f"\nUnfreezing ALL parameters for {backbone} (Focal Loss Training)...")
    for param in model.parameters():
        param.requires_grad = True

    # 가중치 설정: DR(0.5), Glaucoma(4.0), AMD(6.0)
    alpha_weights = torch.tensor([0.5, 4.0, 6.0]).to(device)
    print(f"Using Focal Loss (alpha=[0.5, 4.0, 6.0], gamma=2.0)")
    criterion = FocalLoss(alpha=alpha_weights, gamma=2.0).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # 🔥 [수정] verbose=True 제거
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    os.makedirs(save_dir, exist_ok=True)
    best_val_f1 = 0.0
    ckpt_path = os.path.join(save_dir, f"best_{backbone}_focal.pt")

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    print(f"Start Training Task 2.1 ({backbone}) with Strong Focal Loss...")

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0
        y_val_true, y_val_pred = [], []

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                val_loss += criterion(outputs, labels).item() * imgs.size(0)

                probs = torch.sigmoid(outputs)
                preds = (probs > 0.35).int().cpu().numpy()
                y_val_true.extend(labels.cpu().numpy())
                y_val_pred.extend(preds)

        val_loss /= len(val_loader.dataset)
        y_val_true = np.array(y_val_true)
        y_val_pred = np.array(y_val_pred)
        val_f1 = f1_score(y_val_true, y_val_pred, average="macro", zero_division=0)

        print(
            f"[{backbone}] Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val F1: {val_f1:.4f}"
        )

        scheduler.step(val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), ckpt_path)
            print(f"  >>> Saved best model (Best F1: {best_val_f1:.4f})")

    # ====================================================
    # 🔥 [핵심 기능] 상세 Offline Test 리포트 출력
    # ====================================================
    print("\n[Step 2] Running Detailed Offline Test...")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            preds = (torch.sigmoid(model(imgs)) > 0.35).int().cpu().numpy()
            y_true.extend(labels.numpy())
            y_pred.extend(preds)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    disease_names = ["DR", "Glaucoma", "AMD"]

    print(f"\n===== Offline Test Report (Task 2.1 Focal Loss) =====")
    
    # 1. 질환별 상세 지표 (Precision, Recall, F1)
    # 이 결과를 복사해서 보고서 Table로 만드시면 됩니다.
    print(classification_report(y_true, y_pred, target_names=disease_names, zero_division=0))
    
    # 2. 기존 방식 (Average F1)
    total_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    print(f"Final Macro Average F1-score : {total_f1:.4f}")

    generate_submission(
        model, device, onsite_template, onsite_image_dir, submission_path
    )


if __name__ == "__main__":
    # 윈도우 경로 설정
    BASE_DIR = r"C:\Users\DSU\Desktop\DeepLearning_Final\final_project_resources"

    train_csv = os.path.join(BASE_DIR, "train.csv")
    val_csv = os.path.join(BASE_DIR, "val.csv")
    test_csv = os.path.join(BASE_DIR, "offsite_test.csv")
    onsite_template = os.path.join(BASE_DIR, "onsite_test_submission.csv")

    train_image_dir = os.path.join(BASE_DIR, "images", "train")
    val_image_dir = os.path.join(BASE_DIR, "images", "val")
    test_image_dir = os.path.join(BASE_DIR, "images", "offsite_test")
    onsite_image_dir = os.path.join(BASE_DIR, "images", "onsite_test")

    backbone_name = "resnet18"
    # ckpt_resnet18_ep50.pt 파일이 있는지 꼭 확인하세요!
    pretrained_ckpt = os.path.join(
        BASE_DIR, "pretrained_backbone", "ckpt_resnet18_ep50.pt"
    )

    submission_file = f"{backbone_name}_task2-1_submission.csv"

    train_focal_loss(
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
        epochs=50, # 시간 없으면 10~20으로 줄이세요
        batch_size=32,
        lr=1e-5,
    )