# Deep Learning Final Project: Multi-label Retinal Disease Classification

**Team Name:** BBageon
**Author:** GeonUKim

## 1. Project Overview
This project aims to improve the performance of multi-label retinal disease classification (Diabetic Retinopathy, Glaucoma, AMD) using the ODIR dataset. To address challenges such as limited data and class imbalance, we implemented various deep learning strategies:

* **Task 1: Transfer Learning** (ResNet18, EfficientNet Baselines)
* **Task 2: Advanced Loss Functions** (Focal Loss, Class-Balanced Loss)
* **Task 3: Attention Mechanisms** (Squeeze-and-Excitation, Multi-Head Attention)
* **Task 4: Ensemble Learning** (Soft Voting Strategy for SOTA performance)

---

## 2. ⚠️ IMPORTANT: Data & Path Configuration (Must Read)

### **[NOTE] Missing Images Folder**
**Due to file size limits, the `images/` folder containing the training dataset is NOT included in this submission.**
* Please ensure that you have the ODIR dataset `images/` folder ready on your local machine.
* You do **NOT** need to move your image folder; simply set the path as described below.

### **How to Setup:**
1.  Open the python script you want to run (e.g., `Solo_task1-3.py`, `Solo_task4.py`).
2.  Scroll down to the `if __name__ == "__main__":` block at the bottom.
3.  Locate the `BASE_DIR` variable:
    ```python
    # Example (Change this to your actual path)
    BASE_DIR = r"C:\Users\DSU\Desktop\DeepLearning_Final\final_project_resources"
    ```
4.  **Change this string** to the absolute path of the directory where you unzipped the project files (where the `images/` and `pretrained_backbone/` folders are located).

---

## 3. Environment Dependencies

To run the codes, the following Python libraries are required. You can install them via pip:

```bash
pip install torch torchvision pandas numpy scikit-learn pillow

```

---

## 4. Source Code Description & Usage

Run the following scripts in your terminal to reproduce the results for each task.

### **[Task 1] Transfer Learning**

* **`Solo_task1-1.py`**: No fine-tuning (Random Initialization).
* **`Solo_task1-2.py`**: Frozen backbone (Fine-tune classifier only).
* **`Solo_task1-3.py`**: Full fine-tuning with ResNet18.
* *Note:* Uses `pretrained_backbone/ckpt_resnet18_ep50.pt` for initialization.



### **[Task 2] Loss Functions**

* **`Solo_task2-1.py`**: Training with **Focal Loss** to handle hard examples.
* **`Solo_task2-2.py`**: Training with **Class-Balanced Loss** to handle imbalanced data.

### **[Task 3] Attention Mechanisms**

* **`Solo_task3-1.py`**: Training **SE-ResNet18** (Squeeze-and-Excitation Block).
* **`Solo_task3-2.py`**: Training **MHA-ResNet18** (Multi-Head Attention Module).

### **[Task 4] Ensemble Learning (Best Performance)**

* **`Solo_task4.py`**: **Soft Voting Ensemble** of SE-ResNet18 and MHA-ResNet18.
* **⚠️ Note for Execution:** This script loads the trained model weights submitted with this zip file (**`Solo_task3-1.pt`** and **`Solo_task3-2.pt`**). Please ensure these `.pt` files are located in the same directory defined in `BASE_DIR`.



---

## 5. Outputs

After execution, the following results will be generated:

1. **Console Logs:**
* Real-time training progress.
* **Offline Test Report:** Detailed classification metrics (Precision, Recall, F1-score) for each disease.


2. **Model Checkpoints:**
* Trained model weights will be saved in `checkpoints_task*` folders.


3. **Submission CSV:**
* Kaggle submission files (e.g., `Ensemble_SE_MHA_submission.csv`) will be generated in the root directory.