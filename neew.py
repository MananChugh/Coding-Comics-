!pip install -q transformers timm pytesseract scikit-learn matplotlib pandas openpyxl

import os
import random
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset

import matplotlib.pyplot as plt

from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoTokenizer,
    RobertaModel,
    CLIPProcessor,
    CLIPModel
)

from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    matthews_corrcoef,
    balanced_accuracy_score,
    roc_curve,
    auc,
    roc_auc_score,
    precision_recall_fscore_support
)

DATA_ROOT = "/kaggle/input/comics-2/COMICS"

CLASS_FOLDERS = {
    "Angry Dataset Images": "angry",
    "Happy Dataset Images": "happy",
    "Neutral Dataset Images": "neutral",
    "Sad Dataset Images": "sad",
    "Surprise Dataset Images": "surprise"
}

CLASS_NAMES = ["happy", "sad", "neutral", "surprise", "angry"]
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

NUM_EPOCHS = 50
BATCH_SIZE = 4
LR = 5e-5
WEIGHT_DECAY = 1e-4
FEATURE_DIM = 256

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUTPUT_DIR = "/kaggle/working/results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

print("Device:", DEVICE)

if not os.path.exists(DATA_ROOT):
    possible_roots = []

    for root, dirs, files in os.walk("/kaggle/input"):
        folder_names = set(dirs)

        if all(folder in folder_names for folder in CLASS_FOLDERS.keys()):
            possible_roots.append(root)

    if len(possible_roots) > 0:
        DATA_ROOT = possible_roots[0]
        print("Auto-detected DATA_ROOT:", DATA_ROOT)
    else:
        print("Available folders:")
        for root, dirs, files in os.walk("/kaggle/input"):
            print(root)
        raise ValueError("Dataset folder not found. Please check DATA_ROOT.")

print("Using DATA_ROOT:", DATA_ROOT)

def is_image_file(file_name):
    return file_name.lower().endswith(
        (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    )

def get_all_images(folder):
    image_paths = []

    for root, dirs, files in os.walk(folder):
        for file in files:
            if is_image_file(file):
                image_paths.append(os.path.join(root, file))

    return sorted(image_paths)

def extract_text_from_image(image):
    try:
        import pytesseract
        text = pytesseract.image_to_string(image)
        return text.strip()
    except:
        return ""

def build_panel_dataset(root):
    samples = []
    rows = []

    print("\nScanning dataset folders...\n")

    for folder_name, class_name in CLASS_FOLDERS.items():
        class_dir = os.path.join(root, folder_name)

        if not os.path.exists(class_dir):
            print("Missing:", class_dir)
            continue

        images = get_all_images(class_dir)
        label = CLASS_TO_INDEX[class_name]

        panel_count = 0

        for i in range(0, len(images), 3):
            panel_images = images[i:i+3]

            if len(panel_images) == 3:
                samples.append((panel_images, label))
                panel_count += 1

        rows.append({
            "Class": class_name,
            "Images": len(images),
            "Panels": panel_count
        })

        print(folder_name, "->", class_name)
        print("Images:", len(images))
        print("Panels:", panel_count)
        print()

    return samples, pd.DataFrame(rows)

samples, dataset_distribution_df = build_panel_dataset(DATA_ROOT)

if len(samples) == 0:
    raise ValueError("No valid panels found.")

print("Total panels:", len(samples))
display(dataset_distribution_df)

dataset_distribution_df.to_excel(
    f"{OUTPUT_DIR}/dataset_distribution.xlsx",
    index=False
)

plt.figure(figsize=(8, 5))
plt.bar(dataset_distribution_df["Class"], dataset_distribution_df["Panels"])
plt.xlabel("Emotion Class")
plt.ylabel("Number of Panels")
plt.title("Dataset Distribution")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/dataset_distribution.png", dpi=300)
plt.show()

print("\nLoading pretrained models...")

swin_processor = AutoImageProcessor.from_pretrained(
    "microsoft/swin-tiny-patch4-window7-224"
)

swin_model = AutoModel.from_pretrained(
    "microsoft/swin-tiny-patch4-window7-224"
).to(DEVICE)

swin_model.eval()

roberta_tokenizer = AutoTokenizer.from_pretrained("roberta-base")

roberta_model = RobertaModel.from_pretrained(
    "roberta-base"
).to(DEVICE)

roberta_model.eval()

clip_processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)

clip_model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32"
).to(DEVICE)

clip_model.eval()

@torch.no_grad()
def extract_facial_feature(image):
    inputs = swin_processor(
        images=image,
        return_tensors="pt"
    ).to(DEVICE)

    outputs = swin_model(**inputs)

    feature = outputs.last_hidden_state.mean(dim=1)

    return feature.squeeze(0).cpu()


@torch.no_grad()
def extract_textual_feature(text):
    if text == "":
        text = "no text"

    inputs = roberta_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(DEVICE)

    outputs = roberta_model(**inputs)

    feature = outputs.last_hidden_state[:, 0, :]

    return feature.squeeze(0).cpu()


@torch.no_grad()
def extract_background_feature(image):
    inputs = clip_processor(
        images=image,
        return_tensors="pt"
    )

    pixel_values = inputs["pixel_values"].to(DEVICE)

    vision_outputs = clip_model.vision_model(
        pixel_values=pixel_values
    )

    pooled_output = vision_outputs.pooler_output

    feature = clip_model.visual_projection(
        pooled_output
    )

    return feature.squeeze(0).cpu()

print("\nExtracting panel-level features...")

panel_features = []
panel_labels = []

for image_paths, label in tqdm(samples):
    facial_features = []
    textual_features = []
    background_features = []

    for img_path in image_paths:
        image = Image.open(img_path).convert("RGB")

        facial_features.append(
            extract_facial_feature(image)
        )

        text = extract_text_from_image(image)

        textual_features.append(
            extract_textual_feature(text)
        )

        background_features.append(
            extract_background_feature(image)
        )

    # Mean pooling across 3 images
    F_f = torch.stack(facial_features).mean(dim=0)
    F_t = torch.stack(textual_features).mean(dim=0)
    F_b = torch.stack(background_features).mean(dim=0)

    panel_features.append((F_f, F_t, F_b, label))
    panel_labels.append(label)

print("Feature extraction completed.")

class ComicFeatureDataset(Dataset):
    def __init__(self, features):
        self.features = features

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        F_f, F_t, F_b, label = self.features[idx]

        return (
            F_f.float(),
            F_t.float(),
            F_b.float(),
            torch.tensor(label).long()
        )

dataset = ComicFeatureDataset(panel_features)

def safe_classwise_split(labels, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42):
    random.seed(seed)
    np.random.seed(seed)

    labels = np.array(labels)
    class_indices = defaultdict(list)

    for idx, label in enumerate(labels):
        class_indices[label].append(idx)

    train_idx = []
    val_idx = []
    test_idx = []

    for label, indices in class_indices.items():
        indices = list(indices)
        random.shuffle(indices)

        n = len(indices)

        n_train = int(round(train_ratio * n))
        n_val = int(round(val_ratio * n))
        n_test = n - n_train - n_val

        if n >= 3:
            if n_val < 1:
                n_val = 1
                n_train -= 1

            if n_test < 1:
                n_test = 1
                n_train -= 1

        if n_train < 1:
            n_train = max(1, n - n_val - n_test)

        train_part = indices[:n_train]
        val_part = indices[n_train:n_train+n_val]
        test_part = indices[n_train+n_val:]

        train_idx.extend(train_part)
        val_idx.extend(val_part)
        test_idx.extend(test_part)

    random.shuffle(train_idx)
    random.shuffle(val_idx)
    random.shuffle(test_idx)

    return train_idx, val_idx, test_idx


train_idx, val_idx, test_idx = safe_classwise_split(
    panel_labels,
    train_ratio=0.70,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42
)

train_set = Subset(dataset, train_idx)
val_set = Subset(dataset, val_idx)
test_set = Subset(dataset, test_idx)

train_loader = DataLoader(
    train_set,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True
)

val_loader = DataLoader(
    val_set,
    batch_size=BATCH_SIZE,
    shuffle=False,
    drop_last=False
)

test_loader = DataLoader(
    test_set,
    batch_size=BATCH_SIZE,
    shuffle=False,
    drop_last=False
)

split_df = pd.DataFrame({
    "Split": ["Training", "Validation", "Testing"],
    "Percentage": ["70%", "15%", "15%"],
    "Panels": [len(train_set), len(val_set), len(test_set)]
})

print("\nDataset Split")
display(split_df)

split_df.to_excel(
    f"{OUTPUT_DIR}/dataset_split.xlsx",
    index=False
)

plt.figure(figsize=(7, 5))
plt.bar(split_df["Split"], split_df["Panels"])
plt.xlabel("Dataset Split")
plt.ylabel("Number of Panels")
plt.title("Dataset Split")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/dataset_split.png", dpi=300)
plt.show()

class ModeratorEmotionModel(nn.Module):
    def __init__(self, facial_dim, text_dim, background_dim, hidden_dim, num_classes):
        super().__init__()

        self.facial_proj = nn.Sequential(
            nn.Linear(facial_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.50)
        )

        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.50)
        )

        self.background_proj = nn.Sequential(
            nn.Linear(background_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.50)
        )

        # Learnable fusion weights:
        # F_f, F_t, F_b, M_ft, M_fb
        self.fusion_weights = nn.Parameter(torch.ones(5))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.50),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, F_f, F_t, F_b):
        F_f = self.facial_proj(F_f)
        F_t = self.text_proj(F_t)
        F_b = self.background_proj(F_b)

        # Moderator interactions
        M_ft = F_f * F_t
        M_fb = F_f * F_b

        weights = torch.softmax(self.fusion_weights, dim=0)

        Z = (
            weights[0] * F_f +
            weights[1] * F_t +
            weights[2] * F_b +
            weights[3] * M_ft +
            weights[4] * M_fb
        )

        logits = self.classifier(Z)

        return logits, weights


sample_Ff, sample_Ft, sample_Fb, _ = panel_features[0]

model = ModeratorEmotionModel(
    facial_dim=sample_Ff.shape[0],
    text_dim=sample_Ft.shape[0],
    background_dim=sample_Fb.shape[0],
    hidden_dim=FEATURE_DIM,
    num_classes=len(CLASS_NAMES)
).to(DEVICE)

criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

history = {
    "Epoch": [],
    "Train Loss": [],
    "Train Accuracy": [],
    "Validation Loss": [],
    "Validation Accuracy": []
}

def run_epoch(loader, training=True):
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0
    y_true_epoch = []
    y_pred_epoch = []

    for F_f, F_t, F_b, labels_batch in loader:
        F_f = F_f.to(DEVICE)
        F_t = F_t.to(DEVICE)
        F_b = F_b.to(DEVICE)
        labels_batch = labels_batch.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            logits, _ = model(F_f, F_t, F_b)
            loss = criterion(logits, labels_batch)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()

        preds = torch.argmax(
            torch.softmax(logits, dim=1),
            dim=1
        )

        y_true_epoch.extend(
            labels_batch.detach().cpu().numpy()
        )

        y_pred_epoch.extend(
            preds.detach().cpu().numpy()
        )

    avg_loss = total_loss / len(loader)

    acc = accuracy_score(
        y_true_epoch,
        y_pred_epoch
    )

    return avg_loss, acc


print("\nTraining started...\n")

for epoch in range(NUM_EPOCHS):
    train_loss, train_acc = run_epoch(
        train_loader,
        training=True
    )

    val_loss, val_acc = run_epoch(
        val_loader,
        training=False
    )

    history["Epoch"].append(epoch + 1)
    history["Train Loss"].append(train_loss)
    history["Train Accuracy"].append(train_acc)
    history["Validation Loss"].append(val_loss)
    history["Validation Accuracy"].append(val_acc)

    print(
        f"Epoch [{epoch+1}/{NUM_EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} "
        f"| Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
    )

history_df = pd.DataFrame(history)

print("\nTraining History")
display(history_df)

history_df.to_excel(
    f"{OUTPUT_DIR}/training_history.xlsx",
    index=False
)

# Accuracy curve
plt.figure(figsize=(8, 5))
plt.plot(
    history_df["Epoch"],
    history_df["Train Accuracy"],
    marker="o",
    label="Training Accuracy"
)
plt.plot(
    history_df["Epoch"],
    history_df["Validation Accuracy"],
    marker="o",
    label="Validation Accuracy"
)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/accuracy_curve.png", dpi=300)
plt.show()

# Loss curve
plt.figure(figsize=(8, 5))
plt.plot(
    history_df["Epoch"],
    history_df["Train Loss"],
    marker="o",
    label="Training Loss"
)
plt.plot(
    history_df["Epoch"],
    history_df["Validation Loss"],
    marker="o",
    label="Validation Loss"
)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/loss_curve.png", dpi=300)
plt.show()

model.eval()

y_true = []
y_pred = []
y_prob = []

with torch.no_grad():
    for F_f, F_t, F_b, labels_batch in test_loader:
        F_f = F_f.to(DEVICE)
        F_t = F_t.to(DEVICE)
        F_b = F_b.to(DEVICE)

        logits, _ = model(F_f, F_t, F_b)

        probs = torch.softmax(logits, dim=1)

        preds = torch.argmax(
            probs,
            dim=1
        )

        y_true.extend(labels_batch.numpy())
        y_pred.extend(preds.cpu().numpy())
        y_prob.extend(probs.cpu().numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob = np.array(y_prob)

accuracy = accuracy_score(y_true, y_pred)

macro_precision = precision_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_precision = precision_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

weighted_recall = recall_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

weighted_f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

balanced_acc = balanced_accuracy_score(
    y_true,
    y_pred
)

mcc = matthews_corrcoef(
    y_true,
    y_pred
)

try:
    y_true_bin = label_binarize(
        y_true,
        classes=list(range(len(CLASS_NAMES)))
    )

    roc_auc_macro = roc_auc_score(
        y_true_bin,
        y_prob,
        average="macro",
        multi_class="ovr"
    )
except:
    roc_auc_macro = np.nan

metrics_df = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1-score",
        "Weighted Precision",
        "Weighted Recall",
        "Weighted F1-score",
        "Balanced Accuracy",
        "MCC",
        "ROC-AUC Macro"
    ],
    "Score": [
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1,
        weighted_precision,
        weighted_recall,
        weighted_f1,
        balanced_acc,
        mcc,
        roc_auc_macro
    ]
})

print("\nFinal Metrics")
display(metrics_df)

metrics_df.to_excel(
    f"{OUTPUT_DIR}/final_metrics.xlsx",
    index=False
)

plt.figure(figsize=(10, 5))
plt.bar(metrics_df["Metric"], metrics_df["Score"])
plt.xticks(rotation=45, ha="right")
plt.ylabel("Score")
plt.title("Final Test Performance")
plt.ylim(0, 1.05)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/final_metrics_bar_graph.png", dpi=300)
plt.show()

precision, recall, f1, support = precision_recall_fscore_support(
    y_true,
    y_pred,
    labels=list(range(len(CLASS_NAMES))),
    zero_division=0
)

classwise_df = pd.DataFrame({
    "Class": CLASS_NAMES,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1,
    "Support": support
})

print("\nClass-wise Metrics")
display(classwise_df)

classwise_df.to_excel(
    f"{OUTPUT_DIR}/classwise_metrics.xlsx",
    index=False
)

plt.figure(figsize=(8, 5))
plt.bar(classwise_df["Class"], classwise_df["F1-score"])
plt.xlabel("Emotion Class")
plt.ylabel("F1-score")
plt.title("Class-wise F1-score")
plt.ylim(0, 1.05)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/classwise_f1_score.png", dpi=300)
plt.show()

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(CLASS_NAMES)))
)

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

print("\nConfusion Matrix")
display(cm_df)

cm_df.to_excel(
    f"{OUTPUT_DIR}/confusion_matrix.xlsx"
)

plt.figure(figsize=(7, 6))
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix")
plt.colorbar()
plt.xticks(
    np.arange(len(CLASS_NAMES)),
    CLASS_NAMES,
    rotation=45
)
plt.yticks(
    np.arange(len(CLASS_NAMES)),
    CLASS_NAMES
)
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=300)
plt.show()

# Normalized confusion matrix
cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
cm_norm = np.nan_to_num(cm_norm)

cm_norm_df = pd.DataFrame(
    cm_norm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

cm_norm_df.to_excel(
    f"{OUTPUT_DIR}/normalized_confusion_matrix.xlsx"
)

plt.figure(figsize=(7, 6))
plt.imshow(cm_norm, interpolation="nearest")
plt.title("Normalized Confusion Matrix")
plt.colorbar()
plt.xticks(
    np.arange(len(CLASS_NAMES)),
    CLASS_NAMES,
    rotation=45
)
plt.yticks(
    np.arange(len(CLASS_NAMES)),
    CLASS_NAMES
)
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

for i in range(cm_norm.shape[0]):
    for j in range(cm_norm.shape[1]):
        plt.text(
            j,
            i,
            f"{cm_norm[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/normalized_confusion_matrix.png", dpi=300)
plt.show()

y_true_bin = label_binarize(
    y_true,
    classes=list(range(len(CLASS_NAMES)))
)

fpr = {}
tpr = {}
roc_auc = {}

plt.figure(figsize=(8, 6))

for i, class_name in enumerate(CLASS_NAMES):
    try:
        fpr[i], tpr[i], _ = roc_curve(
            y_true_bin[:, i],
            y_prob[:, i]
        )

        roc_auc[i] = auc(
            fpr[i],
            tpr[i]
        )

        plt.plot(
            fpr[i],
            tpr[i],
            label=f"{class_name} AUC = {roc_auc[i]:.4f}"
        )

    except:
        roc_auc[i] = np.nan

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Chance"
)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/roc_curves.png", dpi=300)
plt.show()

roc_df = pd.DataFrame({
    "Class": CLASS_NAMES,
    "ROC-AUC": [
        roc_auc[i] for i in range(len(CLASS_NAMES))
    ]
})

print("\nClass-wise ROC-AUC")
display(roc_df)

roc_df.to_excel(
    f"{OUTPUT_DIR}/roc_auc_classwise.xlsx",
    index=False
)

plt.figure(figsize=(8, 5))
plt.bar(
    roc_df["Class"],
    roc_df["ROC-AUC"]
)
plt.xlabel("Emotion Class")
plt.ylabel("ROC-AUC")
plt.title("Class-wise ROC-AUC")
plt.ylim(0, 1.05)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/classwise_roc_auc.png", dpi=300)
plt.show()

fusion_names = [
    "Facial Feature",
    "Textual Feature",
    "Background Feature",
    "Facial-Text Moderator Mft",
    "Facial-Background Moderator Mfb"
]

final_weights = torch.softmax(
    model.fusion_weights.detach().cpu(),
    dim=0
).numpy()

fusion_df = pd.DataFrame({
    "Fusion Component": fusion_names,
    "Learned Weight": final_weights
})

print("\nLearned Fusion Weights")
display(fusion_df)

fusion_df.to_excel(
    f"{OUTPUT_DIR}/learned_fusion_weights.xlsx",
    index=False
)

plt.figure(figsize=(10, 5))
plt.bar(
    fusion_df["Fusion Component"],
    fusion_df["Learned Weight"]
)
plt.xticks(rotation=35, ha="right")
plt.ylabel("Learned Weight")
plt.title("Learned Fusion Weights")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/learned_fusion_weights.png", dpi=300)
plt.show()

report_df = pd.DataFrame(
    classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True
    )
).transpose()

print("\nClassification Report")
display(report_df)

report_df.to_excel(
    f"{OUTPUT_DIR}/classification_report.xlsx"
)

torch.save(
    model.state_dict(),
    f"{OUTPUT_DIR}/moderator_emotion_model.pth"
)

print("\nAll results saved in:", OUTPUT_DIR)
print("Code completed successfully.")