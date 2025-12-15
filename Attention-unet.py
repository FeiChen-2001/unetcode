# ==============================
# 0. 环境初始化
# ==============================
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import pandas as pd

# GPU 检查
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# ==============================
# 1. 数据集定义
# ==============================
class CTDataset(Dataset):
    def __init__(self, image_dir, mask_dir, input_size=(320,320)):
        self.image_files = sorted([os.path.join(image_dir,f) for f in os.listdir(image_dir) if f.endswith('.png')])
        self.mask_files = sorted([os.path.join(mask_dir,f) for f in os.listdir(mask_dir) if f.endswith('.png')])
        self.input_size = input_size
        assert len(self.image_files) == len(self.mask_files), "图像和掩码数量不匹配"
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img = Image.open(self.image_files[idx]).convert('L')
        mask = Image.open(self.mask_files[idx]).convert('L')
        img = img.resize(self.input_size, Image.BILINEAR)
        mask = mask.resize(self.input_size, Image.NEAREST)
        img = transforms.ToTensor()(img)
        mask = torch.where(transforms.ToTensor()(mask) > 0.5, 1, 0).long()
        return img, mask

# ==============================
# 2. Attention Gate 模块
# ==============================
class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True)
        self.W_x = nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True)
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

# ==============================
# 3. Attention U-Net 定义
# ==============================
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class AttUNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=2, base_ch=32):
        super().__init__()
        # 编码器
        self.enc1 = DoubleConv(in_ch, base_ch)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(base_ch, base_ch*2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(base_ch*2, base_ch*4)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DoubleConv(base_ch*4, base_ch*8)
        self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(base_ch*8, base_ch*16)
        # 解码器
        self.up4 = nn.ConvTranspose2d(base_ch*16, base_ch*8, 2, stride=2)
        self.att4 = AttentionGate(F_g=base_ch*8, F_l=base_ch*8, F_int=base_ch*4)
        self.dec4 = DoubleConv(base_ch*16, base_ch*8)
        self.up3 = nn.ConvTranspose2d(base_ch*8, base_ch*4, 2, stride=2)
        self.att3 = AttentionGate(F_g=base_ch*4, F_l=base_ch*4, F_int=base_ch*2)
        self.dec3 = DoubleConv(base_ch*8, base_ch*4)
        self.up2 = nn.ConvTranspose2d(base_ch*4, base_ch*2, 2, stride=2)
        self.att2 = AttentionGate(F_g=base_ch*2, F_l=base_ch*2, F_int=base_ch)
        self.dec2 = DoubleConv(base_ch*4, base_ch*2)
        self.up1 = nn.ConvTranspose2d(base_ch*2, base_ch, 2, stride=2)
        self.att1 = AttentionGate(F_g=base_ch, F_l=base_ch, F_int=base_ch//2)
        self.dec1 = DoubleConv(base_ch*2, base_ch)
        self.out_conv = nn.Conv2d(base_ch, out_ch, 1)
        
    def forward(self, x):
        # 编码器
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool1(x1))
        x3 = self.enc3(self.pool2(x2))
        x4 = self.enc4(self.pool3(x3))
        x5 = self.bottleneck(self.pool4(x4))
        # 解码器
        d4 = self.up4(x5)
        x4_att = self.att4(d4, x4)
        d4 = torch.cat([d4, x4_att], dim=1)
        d4 = self.dec4(d4)
        d3 = self.up3(d4)
        x3_att = self.att3(d3, x3)
        d3 = torch.cat([d3, x3_att], dim=1)
        d3 = self.dec3(d3)
        d2 = self.up2(d3)
        x2_att = self.att2(d2, x2)
        d2 = torch.cat([d2, x2_att], dim=1)
        d2 = self.dec2(d2)
        d1 = self.up1(d2)
        x1_att = self.att1(d1, x1)
        d1 = torch.cat([d1, x1_att], dim=1)
        d1 = self.dec1(d1)
        out = self.out_conv(d1)
        return out

# ==============================
# 4. 数据加载
# ==============================
dataPath = r'F:\CT\ImageJ\500个样本切片\DATA_100\排序（800挑出500）'
imageDir = os.path.join(dataPath,'Images')
maskDir = os.path.join(dataPath,'Masks')

dataset = CTDataset(imageDir, maskDir, input_size=(320,320))
num_samples = len(dataset)
indices = list(range(num_samples))
random.shuffle(indices)

train_end = int(0.7*num_samples)
val_end = int(0.85*num_samples)
train_dataset = Subset(dataset, indices[:train_end])
val_dataset = Subset(dataset, indices[train_end:val_end])
test_dataset = Subset(dataset, indices[val_end:])

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# ==============================
# 5. 模型训练
# ==============================
model = AttUNet(in_ch=1, out_ch=2, base_ch=32).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9,0.999))

num_epochs = 50
patience = 10
best_val_loss = float('inf')
epochs_no_improve = 0

train_loss_history, val_loss_history = [], []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0
    for imgs, masks in train_loader:
        imgs, masks = imgs.to(device), masks.squeeze(1).long().to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    train_loss = running_loss / len(train_loader)
    train_loss_history.append(train_loss)
    
    # 验证
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(device), masks.squeeze(1).long().to(device)
            outputs = model(imgs)
            loss = criterion(outputs, masks)
            val_loss += loss.item()
    val_loss /= len(val_loader)
    val_loss_history.append(val_loss)
    
    print(f"Epoch [{epoch+1}/{num_epochs}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
    
    # EarlyStopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_no_improve = 0
        torch.save(model.state_dict(), 'best_attunet_model.pth')
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break

# ==============================
# 6. 测试集评估
# ==============================
model.load_state_dict(torch.load('best_attunet_model.pth'))
model.eval()

all_true, all_pred = [], []
for imgs, masks in test_loader:
    imgs = imgs.to(device)
    with torch.no_grad():
        outputs = model(imgs)
        probs = F.softmax(outputs, dim=1)
        preds = probs[:,1,:,:].cpu().numpy().flatten()
    all_true.extend(masks.numpy().flatten())
    all_pred.extend(preds)

all_true = np.array(all_true)
all_pred = np.array(all_pred)

# ROC & AUC
fpr, tpr, thresholds = roc_curve(all_true, all_pred)
roc_auc = auc(fpr, tpr)
print(f"AUC: {roc_auc:.4f}")

# 绘制ROC
plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, color='b', lw=2, label=f'ROC curve (AUC={roc_auc:.4f})')
plt.plot([0,1],[0,1], color='r', linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()

# ==============================
# 7. 保存指标到 Excel
# ==============================
optimal_threshold = 0.5
all_pred_label = (all_pred >= optimal_threshold).astype(np.uint8)
conf_mat = confusion_matrix(all_true, all_pred_label)
TP = np.diag(conf_mat)
FP = conf_mat.sum(axis=0) - TP
FN = conf_mat.sum(axis=1) - TP
TN = conf_mat.sum() - (TP + FP + FN)

precision = TP / (TP + FP + 1e-8)
recall = TP / (TP + FN + 1e-8)
f1 = 2*(precision*recall)/(precision+recall+1e-8)
iou = TP / (TP + FP + FN + 1e-8)
dice = 2*TP / (2*TP + FP + FN + 1e-8)
accuracy = (TP + TN) / conf_mat.sum()

class_metrics = pd.DataFrame({
    'Class':['background','pore'],
    'Accuracy':accuracy,
    'Precision':precision,
    'Recall':recall,
    'F1Score':f1,
    'IoU':iou,
    'Dice':dice
})
global_metrics = pd.DataFrame({
    'GlobalAccuracy':[accuracy.mean()],
    'MeanPrecision':[precision[1]],
    'MeanRecall':[recall[1]],
    'MeanF1':[f1[1]],
    'MeanIoU':[iou[1]],
    'MeanDice':[dice[1]],
    'AUC':[roc_auc]
})
with pd.ExcelWriter('evaluation_metrics.xlsx') as writer:
    class_metrics.to_excel(writer, sheet_name='Class Metrics', index=False)
    global_metrics.to_excel(writer, sheet_name='Global Metrics', index=False)
    pd.DataFrame({'FPR':fpr,'TPR':tpr}).to_excel(writer, sheet_name='ROC Curve', index=False)

print("所有指标已保存到 evaluation_metrics.xlsx")
