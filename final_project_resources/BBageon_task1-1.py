import os
import pandas as pd
from PIL import Image
import numpy as np  # numpy 추가

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
)


# ========================
# Dataset (Offsite 평가용 - 정답 있음)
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
# Dataset (Onsite 제출용 - 정답 없음) ⭐ 추가됨
# ========================
class InferenceDataset(Dataset):
    def __init__(self, csv_file, image_dir, transform=None):
        self.data = pd.read_csv(csv_file)  # id 컬럼만 사용
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 템플릿의 첫 번째 컬럼(id)이 이미지 파일명
        img_name = self.data.iloc[idx, 0]
        img_path = os.path.join(self.image_dir, img_name)
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, img_name  # 이미지와 파일명 리턴


# ========================
# Build & Load Model
# ========================
def build_model_and_load(backbone, num_classes=3, ckpt_path=None):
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
        print(f"Loading weights from {ckpt_path}...")
        state_dict = torch.load(ckpt_path, map_location=device)
        try:
            model.load_state_dict(state_dict)
        except RuntimeError as e:
            print(f"Standard load failed, trying strict=False. Error: {e}")
            model.load_state_dict(state_dict, strict=False)
    else:
        print(f"Warning: Checkpoint path {ckpt_path} not found! Model is random.")

    return model


# ========================
# Offsite Test Function
# ========================
def no_finetuning_test(
    model, device, test_csv, test_image_dir, batch_size=32, img_size=256
):
    print("\n[Step 1] Running Offsite Test (Local Evaluation)...")

    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    test_ds = RetinaMultiLabelDataset(test_csv, test_image_dir, transform)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = torch.sigmoid(outputs).cpu().numpy()
            preds = (probs > 0.5).astype(int)   # threshold (필요시 0.35로 변경)

            y_true.extend(labels.numpy())
            y_pred.extend(preds)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    disease_names = ["DR", "Glaucoma", "AMD"]

    print("\n===== Offsite Results (Per Disease) =====")
    total_f1 = 0.0
    for i, disease in enumerate(disease_names):
        p = precision_score(y_true[:, i], y_pred[:, i], zero_division=0)
        r = recall_score(y_true[:, i], y_pred[:, i], zero_division=0)
        f1 = f1_score(y_true[:, i], y_pred[:, i], zero_division=0)
        total_f1 += f1
        print(f"{disease} | Precision: {p:.4f} | Recall: {r:.4f} | F1: {f1:.4f}")

    print("\n===== Offsite Results (Macro Average) =====")
    p_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    r_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"Macro Avg | Precision: {p_macro:.4f} | Recall: {r_macro:.4f} | F1: {f1_macro:.4f}")

    print("\n===== Offsite Results (Average of 3 disease F1) =====")
    print(f"Average F1 (3 diseases): {total_f1/3:.4f}")



# ========================
# Onsite Submission Function ⭐ 추가됨
# ========================
def generate_submission(
    model, device, template_csv, image_dir, save_path, batch_size=32, img_size=256
):
    print(f"\n[Step 2] Generating Onsite Submission for Kaggle...")

    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    # Inference Dataset 사용
    test_ds = InferenceDataset(template_csv, image_dir, transform)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model.eval()
    ids = []
    preds_list = []

    with torch.no_grad():
        for imgs, img_names in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).int().cpu().numpy()  # 0/1 이진 분류

            ids.extend(img_names)
            preds_list.extend(preds)

    preds_array = np.array(preds_list)

    # Kaggle 포맷으로 저장 (ID, D, G, A)
    submission = pd.DataFrame(
        {
            "id": ids,
            "D": preds_array[:, 0],
            "G": preds_array[:, 1],
            "A": preds_array[:, 2],
        }
    )

    submission.to_csv(save_path, index=False)
    print(f"✅ Submission saved to: {save_path}")


# ========================
# Main
# ========================
if __name__ == "__main__":
    # 1. 경로 설정
    BASE_DIR = r"C:\Users\DSU\Desktop\DeepLearning_Final\final_project_resources"

    # Offsite 경로
    offsite_csv = os.path.join(BASE_DIR, "offsite_test.csv")
    offsite_img_dir = os.path.join(BASE_DIR, "images", "offsite_test")

    # Onsite 경로 (⭐ 추가됨)
    onsite_template = os.path.join(BASE_DIR, "onsite_test_submission.csv")
    onsite_img_dir = os.path.join(BASE_DIR, "images", "onsite_test")

    # 모델 경로
    backbone_name = "efficientnet"  # or "efficientnet"
    ckpt_path = os.path.join(
        BASE_DIR, "pretrained_backbone", "ckpt_efficientnet_ep50.pt"
    )

    submission_filename = f"{backbone_name}_task1-1_submission.csv"

    # 2. 모델 로드 (공통)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_and_load(backbone_name, num_classes=3, ckpt_path=ckpt_path).to(
        device
    )

    # 3. Offsite Test 실행 (성적 확인용)
    no_finetuning_test(model, device, offsite_csv, offsite_img_dir)

    # 4. Onsite Submission 생성 (Kaggle 제출용)
    generate_submission(
        model, device, onsite_template, onsite_img_dir, submission_filename
    )
