import os
import pandas as pd
from PIL import Image
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# ⭐ 상세 리포트를 위해 추가
from sklearn.metrics import f1_score, classification_report

# ==========================================
# 1. Dataset Classes (기존과 동일)
# ==========================================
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

# ==========================================
# 2. Model Classes (가중치 로드를 위해 정의 필요)
# ==========================================

# --- [Model A] SE-ResNet18 ---
class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class ResNet18_SE(nn.Module):
    def __init__(self, num_classes=3):
        super(ResNet18_SE, self).__init__()
        backbone = models.resnet18(weights=None)
        
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1
        self.se1 = SEBlock(64)
        self.layer2 = backbone.layer2
        self.se2 = SEBlock(128)
        self.layer3 = backbone.layer3
        self.se3 = SEBlock(256)
        self.layer4 = backbone.layer4
        self.se4 = SEBlock(512)

        self.avgpool = backbone.avgpool
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.se1(self.layer1(x))
        x = self.se2(self.layer2(x))
        x = self.se3(self.layer3(x))
        x = self.se4(self.layer4(x))
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

# --- [Model B] MHA-ResNet18 ---
class MHABlock(nn.Module):
    def __init__(self, in_channels, num_heads=8):
        super(MHABlock, self).__init__()
        self.mha = nn.MultiheadAttention(embed_dim=in_channels, num_heads=num_heads, batch_first=True)
        self.layernorm = nn.LayerNorm(in_channels)

    def forward(self, x):
        b, c, h, w = x.size()
        x_flat = x.view(b, c, -1).permute(0, 2, 1)
        attn_output, _ = self.mha(query=x_flat, key=x_flat, value=x_flat)
        x_out = self.layernorm(x_flat + attn_output)
        x_out = x_out.permute(0, 2, 1).view(b, c, h, w)
        return x_out

class ResNet18_MHA(nn.Module):
    def __init__(self, num_classes=3):
        super(ResNet18_MHA, self).__init__()
        backbone = models.resnet18(weights=None)
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.mha = MHABlock(in_channels=512, num_heads=8)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.mha(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

# ==========================================
# 3. Ensemble Logic
# ==========================================
def get_probabilities(model, loader, device):
    """모델의 예측 확률값(Probabilities)을 추출하는 함수"""
    model.eval()
    all_probs = []
    all_labels = [] # InferenceDataset일 경우 비어있음
    
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 2: # (img, label) or (img, id)
                imgs = batch[0].to(device)
                # Labels는 평가용일 때만 저장
                if isinstance(batch[1], torch.Tensor):
                    all_labels.extend(batch[1].numpy())
            
            outputs = model(imgs)
            probs = torch.sigmoid(outputs).cpu().numpy()
            all_probs.extend(probs)
            
    return np.array(all_probs), np.array(all_labels)

def run_ensemble(
    test_csv, onsite_template, 
    test_image_dir, onsite_image_dir,
    ckpt_se, ckpt_mha, 
    submission_path, img_size=256
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔹 Running Ensemble on {device}...")

    # 1. 데이터 로더 준비
    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # (A) 성능 검증용 (Offsite Test)
    offsite_ds = RetinaMultiLabelDataset(test_csv, test_image_dir, eval_transform)
    offsite_loader = DataLoader(offsite_ds, batch_size=32, shuffle=False)

    # (B) 제출용 (Onsite Submission)
    onsite_ds = InferenceDataset(onsite_template, onsite_image_dir, eval_transform)
    onsite_loader = DataLoader(onsite_ds, batch_size=32, shuffle=False)

    # 2. 모델 로드 (구조 생성 -> 가중치 입히기)
    print("🔹 Loading Models...")
    
    # Model 1: SE-ResNet
    model_se = ResNet18_SE(num_classes=3).to(device)
    try:
        model_se.load_state_dict(torch.load(ckpt_se, map_location=device))
        print("✅ SE-ResNet loaded successfully.")
    except Exception as e:
        print(f"⚠️ Error loading SE-ResNet: {e}")

    # Model 2: MHA-ResNet
    model_mha = ResNet18_MHA(num_classes=3).to(device)
    try:
        model_mha.load_state_dict(torch.load(ckpt_mha, map_location=device))
        print("✅ MHA-ResNet loaded successfully.")
    except Exception as e:
        print(f"⚠️ Error loading MHA-ResNet: {e}")

    # 3. Offsite Test 성능 평가 (F1 Score 확인)
    print("\n[Evaluation] Calculating Ensemble F1 Score on Offsite Test...")
    
    probs_se, true_labels = get_probabilities(model_se, offsite_loader, device)
    probs_mha, _ = get_probabilities(model_mha, offsite_loader, device)
    
    # 🔥 앙상블 핵심: 확률 평균 (Soft Voting)
    avg_probs = (probs_se + probs_mha) / 2
    
    # Threshold 적용
    preds = (avg_probs > 0.35).astype(int)
    
    # 결과 출력
    disease_names = ["DR", "Glaucoma", "AMD"]
    
    print("-" * 50)
    print(f"===== Offline Test Report (Task 4 Ensemble) =====")
    
    # 1. 상세 지표 출력 (보고서용)
    print(classification_report(true_labels, preds, target_names=disease_names, zero_division=0))
    
    # 2. 평균 점수 출력
    total_f1 = f1_score(true_labels, preds, average='macro', zero_division=0)
    print(f"Final Macro Average F1-score : {total_f1:.4f}")
    print("-" * 50)

    # 4. Onsite Submission 생성
    print("\n[Submission] Generating Ensemble Submission...")
    
    probs_se_sub, _ = get_probabilities(model_se, onsite_loader, device)
    probs_mha_sub, _ = get_probabilities(model_mha, onsite_loader, device)
    
    # 확률 평균
    final_probs = (probs_se_sub + probs_mha_sub) / 2
    final_preds = (final_probs > 0.35).astype(int)
    
    # ID 가져오기
    ids = [data[1] for data in onsite_ds] # img_name list

    # CSV 저장
    submission = pd.DataFrame({
        "id": ids,
        "D": final_preds[:, 0],
        "G": final_preds[:, 1],
        "A": final_preds[:, 2],
    })
    
    submission.to_csv(submission_path, index=False)
    print(f"✅ Ensemble Submission saved to: {submission_path}")

if __name__ == "__main__":
    BASE_DIR = r"C:\Users\DSU\Desktop\DeepLearning_Final\final_project_resources"

    # 데이터 경로
    test_csv = os.path.join(BASE_DIR, "offsite_test.csv")
    test_image_dir = os.path.join(BASE_DIR, "images", "offsite_test")
    
    onsite_template = os.path.join(BASE_DIR, "onsite_test_submission.csv")
    onsite_image_dir = os.path.join(BASE_DIR, "images", "onsite_test")

    ckpt_se = os.path.join(BASE_DIR, "BBageon_task3-1.pt")   # SE 모델
    ckpt_mha = os.path.join(BASE_DIR, "BBageon_task3-2.pt")  # MHA 모델

    submission_file = "Ensemble_SE_MHA_submission.csv"

    # 파일 존재 여부 확인
    if not os.path.exists(ckpt_se) or not os.path.exists(ckpt_mha):
        print("❌ Error: Checkpoint files not found!")
        print(f"Please ensure '{ckpt_se}' and '{ckpt_mha}' are in the correct directory.")
    else:
        run_ensemble(
            # ... 나머지 인자는 동일 ...
            ckpt_se=ckpt_se,
            ckpt_mha=ckpt_mha,
            submission_path=submission_file
        )