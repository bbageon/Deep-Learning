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
# 2. SE Block 구현 (Task 3.1 핵심)
# ========================
class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        # Squeeze: Global Average Pooling
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # Excitation: FC -> ReLU -> FC -> Sigmoid
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        # 1. Squeeze
        y = self.avg_pool(x).view(b, c)
        # 2. Excitation
        y = self.fc(y).view(b, c, 1, 1)
        # 3. Scale 
        return x * y.expand_as(x)


# ========================
# 3. SE-ResNet18 모델 정의 (수정됨)
# ========================
class ResNet18_SE(nn.Module):
    def __init__(self, num_classes=3, pretrained=False, ckpt_path=None):
        super(ResNet18_SE, self).__init__()

        # 1. 기본 ResNet18 로드 (weights=None 권장)
        backbone = models.resnet18(weights=None)

        # 제공된 가중치 로드 (Backbone에 먼저 로드)
        if ckpt_path and os.path.exists(ckpt_path):
            print(f"Loading pretrained weights from {ckpt_path}...")
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            state_dict = torch.load(ckpt_path, map_location=device)
            
            # 🔥 [핵심 수정] 충돌 나는 fc 레이어 가중치 제거
            if 'fc.weight' in state_dict: del state_dict['fc.weight']
            if 'fc.bias' in state_dict: del state_dict['fc.bias']

            # strict=False로 설정하여 fc 제외하고 나머지 로드
            try:
                backbone.load_state_dict(state_dict, strict=False)
                print("✅ Loaded backbone weights (excluding 'fc' layer)")
            except Exception as e:
                print(f"⚠️ Error loading weights: {e}")

        # 2. 계층 분리 및 SE Block 삽입
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1
        self.se1 = SEBlock(64)  # Layer1 output: 64

        self.layer2 = backbone.layer2
        self.se2 = SEBlock(128)  # Layer2 output: 128

        self.layer3 = backbone.layer3
        self.se3 = SEBlock(256)  # Layer3 output: 256

        self.layer4 = backbone.layer4
        self.se4 = SEBlock(512)  # Layer4 output: 512

        self.avgpool = backbone.avgpool
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.se1(x)  # ⭐ SE 적용

        x = self.layer2(x)
        x = self.se2(x)  # ⭐ SE 적용

        x = self.layer3(x)
        x = self.se3(x)  # ⭐ SE 적용

        x = self.layer4(x)
        x = self.se4(x)  # ⭐ SE 적용

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ========================
# 4. Helper Functions
# ========================
def generate_submission(
    model, device, template_csv, image_dir, save_path, img_size=256
):
    print(f"\n[Step 3] Generating Onsite Submission for Task 3.1 (SE)...")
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
# 5. Training Loop (Weighted BCE + SE) (수정됨)
# ========================
def train_se_resnet(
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
    save_dir="checkpoints_task3_1",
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

    print(f"\nBuilding ResNet18 with Squeeze-and-Excitation (SE) Blocks...")
    model = ResNet18_SE(num_classes=3, pretrained=False, ckpt_path=pretrained_path).to(device)

    for param in model.parameters():
        param.requires_grad = True

    pos_weight = torch.tensor([0.5, 4.0, 6.0]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # 🔥 [수정] verbose=True 제거
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    os.makedirs(save_dir, exist_ok=True)
    best_val_f1 = 0.0
    ckpt_path = os.path.join(save_dir, f"best_resnet18_se.pt")

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    print(f"Start Training Task 3.1 (SE-ResNet18)...")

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
            f"[SE-ResNet] Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val F1: {val_f1:.4f}"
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

    print(f"\n===== Offline Test Report (Task 3.1 SE) =====")
    
    # 1. 상세 지표 출력 (보고서용)
    print(classification_report(y_true, y_pred, target_names=disease_names, zero_division=0))
    
    # 2. 평균 점수 출력
    total_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    print(f"Final Macro Average F1-score : {total_f1:.4f}")

    generate_submission(
        model, device, onsite_template, onsite_image_dir, submission_path
    )


if __name__ == "__main__":
    BASE_DIR = r"C:\Users\DSU\Desktop\DeepLearning_Final\final_project_resources"

    train_csv = os.path.join(BASE_DIR, "train.csv")
    val_csv = os.path.join(BASE_DIR, "val.csv")
    test_csv = os.path.join(BASE_DIR, "offsite_test.csv")
    onsite_template = os.path.join(BASE_DIR, "onsite_test_submission.csv")

    train_image_dir = os.path.join(BASE_DIR, "images", "train")
    val_image_dir = os.path.join(BASE_DIR, "images", "val")
    test_image_dir = os.path.join(BASE_DIR, "images", "offsite_test")
    onsite_image_dir = os.path.join(BASE_DIR, "images", "onsite_test")

    # ResNet18 + SE 사용
    pretrained_ckpt = os.path.join(
        BASE_DIR, "pretrained_backbone", "ckpt_resnet18_ep50.pt"
    )
    submission_file = "resnet18_task3-1_SE_submission.csv"

    train_se_resnet(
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
        epochs=150, # 시간 여유되면 150 유지, 없으면 줄이세요
        batch_size=32,
        lr=1e-5,
    )