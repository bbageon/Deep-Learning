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

# ⭐ 상세 리포트를 위해 추가
from sklearn.metrics import f1_score, classification_report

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
        try:
            img = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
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
# ⭐ Task 2.2: Class Balanced Loss 구현
# ========================
class CBLoss(nn.Module):
    def __init__(self, samples_per_class, beta=0.9999, gamma=2.0, loss_type="focal"):
        """
        Args:
            samples_per_class (list): 각 클래스별 샘플 수 [N_DR, N_G, N_AMD]
            beta (float): Hyperparameter (보통 0.9999 사용)
            gamma (float): Focal Loss의 gamma (CB-Focal 사용 시)
            loss_type (str): 'sigmoid' (CB-BCE) 또는 'focal' (CB-Focal)
        """
        super(CBLoss, self).__init__()

        # 1. Effective Number of Samples 계산
        effective_num = 1.0 - np.power(beta, samples_per_class)
        weights = (1.0 - beta) / np.array(effective_num)

        # 가중치 정규화 (선택 사항이지만 안정적인 학습을 위해 추천)
        weights = weights / np.sum(weights) * len(samples_per_class)

        self.weights = torch.tensor(weights).float()
        self.loss_type = loss_type
        self.gamma = gamma

    def forward(self, logits, targets):
        # weights를 현재 device로 이동
        device = logits.device
        weights = self.weights.to(device)

        # weights shape: [C] -> [1, C]로 브로드캐스팅
        weights = weights.view(1, -1)

        # 2. Loss 계산
        if self.loss_type == "focal":
            # CB-Focal Loss
            bce_loss = F.binary_cross_entropy_with_logits(
                logits, targets, reduction="none"
            )
            pt = torch.exp(-bce_loss)
            focal_loss = (1 - pt) ** self.gamma * bce_loss
            loss = weights * focal_loss
        else:
            # CB-BCE Loss
            bce_loss = F.binary_cross_entropy_with_logits(
                logits, targets, reduction="none"
            )
            loss = weights * bce_loss

        return loss.mean()


# ========================
# Model Setup
# ========================
def build_model_and_load(backbone="resnet18", num_classes=3, ckpt_path=None):
    # weights=None 추가 (최신 버전 경고 방지)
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
        try:
            model.load_state_dict(state_dict)
        except RuntimeError:
            print("⚠️ Size mismatch detected. Loading weights with strict=False...")
            # fc 레이어 제거 후 로드 (충돌 방지)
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
    print(f"\n[Step 3] Generating Onsite Submission for Task 2.2...")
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
            # Threshold 0.35 적용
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
# Training Function (Class Balanced Loss)
# ========================
def train_cb_loss(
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
    save_dir="checkpoints_task2_2",
):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    # 1. Augmentation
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

    print(f"\nUnfreezing ALL parameters for {backbone} (Task 2.2)...")
    for param in model.parameters():
        param.requires_grad = True

    # ⭐ [핵심] 샘플 수 계산 및 CB Loss 적용
    df = pd.read_csv(train_csv)
    labels = df.iloc[:, 1:].values
    samples_per_class = np.sum(labels, axis=0).tolist()  # [N_DR, N_G, N_AMD]
    print(f"Samples per class: {samples_per_class}")

    # CB-Focal Loss 사용 (BCE보다 성능이 더 좋음)
    criterion = CBLoss(samples_per_class, beta=0.9999, gamma=2.0, loss_type="focal").to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # 🔥 [수정] verbose=True 제거
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    os.makedirs(save_dir, exist_ok=True)
    best_val_f1 = 0.0
    ckpt_path = os.path.join(save_dir, f"best_{backbone}_cb.pt")

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    print(f"Start Training Task 2.2 ({backbone}) with Class Balanced Loss...")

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
                preds = (probs > 0.35).int().cpu().numpy()  # Threshold 0.35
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

    print(f"\n===== Offline Test Report (Task 2.2 Class Balanced Loss) =====")
    
    # 1. 상세 지표 출력 (보고서용)
    print(classification_report(y_true, y_pred, target_names=disease_names, zero_division=0))
    
    # 2. 평균 점수 출력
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
    pretrained_ckpt = os.path.join(
        BASE_DIR, "pretrained_backbone", "ckpt_resnet18_ep50.pt"
    )

    submission_file = f"{backbone_name}_task2-2_submission.csv"

    train_cb_loss(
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
        lr=1e-5,
    )