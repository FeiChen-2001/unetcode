# ==============================
# 0. 环境初始化
# ==============================
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_fscore_support
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# ==============================
# 1. 数据集定义
# ==============================
class CTDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None, input_size=(320, 320)):
        self.image_files = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith('.png')])
        self.mask_files = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir) if f.endswith('.png')])
        self.transform = transform
        self.input_size = input_size
        assert len(self.image_files) == len(self.mask_files), "图像和掩码数量不匹配"
        print(f"找到 {len(self.image_files)} 个图像-掩码对")
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img = Image.open(self.image_files[idx]).convert('L')
        mask = Image.open(self.mask_files[idx]).convert('L')
        img = img.resize(self.input_size, Image.BILINEAR)
        mask = mask.resize(self.input_size, Image.NEAREST)
        img = transforms.ToTensor()(img)
        mask = transforms.ToTensor()(mask)
        mask = torch.where(mask > 0.5, 1, 0).long()
        return img, mask

# ==============================
# 2. 模型定义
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

class TransformerBlock(nn.Module):
    """轻量化Transformer块"""
    def __init__(self, dim=512, num_heads=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim*4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim*4, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        residual = x
        x = self.norm1(x)
        x, _ = self.attn(x, x, x)
        x = x + residual
        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = x + residual
        return x

class TransUNetLite(nn.Module):
    def __init__(self, in_ch=1, out_ch=2, base_ch=32):
        super().__init__()
        self.enc1 = DoubleConv(in_ch, base_ch)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(base_ch, base_ch*2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(base_ch*2, base_ch*4)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DoubleConv(base_ch*4, base_ch*8)
        self.pool4 = nn.MaxPool2d(2)
        self.bottleneck_conv = DoubleConv(base_ch*8, base_ch*16)
        self.transformer = TransformerBlock(dim=base_ch*16)
        self.up4 = nn.ConvTranspose2d(base_ch*16, base_ch*8, 2, stride=2)
        self.dec4 = DoubleConv(base_ch*16, base_ch*8)
        self.up3 = nn.ConvTranspose2d(base_ch*8, base_ch*4, 2, stride=2)
        self.dec3 = DoubleConv(base_ch*8, base_ch*4)
        self.up2 = nn.ConvTranspose2d(base_ch*4, base_ch*2, 2, stride=2)
        self.dec2 = DoubleConv(base_ch*4, base_ch*2)
        self.up1 = nn.ConvTranspose2d(base_ch*2, base_ch, 2, stride=2)
        self.dec1 = DoubleConv(base_ch*2, base_ch)
        self.out_conv = nn.Conv2d(base_ch, out_ch, 1)
        
    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool1(x1))
        x3 = self.enc3(self.pool2(x2))
        x4 = self.enc4(self.pool3(x3))
        x5 = self.bottleneck_conv(self.pool4(x4))
        B, C, H, W = x5.shape
        x5_flat = x5.flatten(2).permute(0,2,1)
        x5_trans = self.transformer(x5_flat)
        x5 = x5_trans.permute(0,2,1).view(B,C,H,W)
        x = self.up4(x5)
        x = torch.cat([x, x4], dim=1)
        x = self.dec4(x)
        x = self.up3(x)
        x = torch.cat([x, x3], dim=1)
        x = self.dec3(x)
        x = self.up2(x)
        x = torch.cat([x, x2], dim=1)
        x = self.dec2(x)
        x = self.up1(x)
        x = torch.cat([x, x1], dim=1)
        x = self.dec1(x)
        x = self.out_conv(x)
        return x

# ==============================
# 3. 数据和模型准备
# ==============================
def setup_data_and_model(data_path, batch_size=4, input_size=(320,320)):
    image_dir = os.path.join(data_path, 'Images')
    mask_dir = os.path.join(data_path, 'Masks')
    dataset = CTDataset(image_dir, mask_dir, input_size=input_size)
    num_samples = len(dataset)
    indices = list(range(num_samples))
    random.shuffle(indices)
    train_split = int(0.7*num_samples)
    val_split = int(0.85*num_samples)
    train_dataset = Subset(dataset, indices[:train_split])
    val_dataset = Subset(dataset, indices[train_split:val_split])
    test_dataset = Subset(dataset, indices[val_split:])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    model = TransUNetLite(in_ch=1, out_ch=2, base_ch=32).to(device)
    return model, train_loader, val_loader, test_loader, dataset

# ==============================
# 4. Early Stopping
# ==============================
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = np.inf
        self.early_stop = False
    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

# ==============================
# 5. 训练函数
# ==============================
def train_model(model, train_loader, val_loader, num_epochs=50, lr=1e-4):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9,0.999), weight_decay=1e-5)
    early_stopping = EarlyStopping(patience=10)
    train_loss_history, val_loss_history = [], []
    print("开始训练...")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for imgs, masks in train_loader:
            imgs = imgs.to(device)
            masks = masks.squeeze(1).long().to(device)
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
        val_loss = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device)
                masks = masks.squeeze(1).long().to(device)
                outputs = model(imgs)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
        val_loss /= len(val_loader)
        val_loss_history.append(val_loss)
        print(f"Epoch [{epoch+1}/{num_epochs}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print("Early stopping triggered.")
            break
    return train_loss_history, val_loss_history

# ==============================
# 6. ROC 分析与评估
# ==============================
def generate_roc_analysis(model, test_loader, device, save_dir='results'):
    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    all_true, all_probs = [], []
    with torch.no_grad():
        for imgs, masks in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = F.softmax(outputs, dim=1)
            pore_probs = probs[:,1,:,:].cpu().numpy().flatten()
            trues = masks.numpy().flatten()
            all_true.extend(trues)
            all_probs.extend(pore_probs)
    all_true = np.array(all_true)
    all_probs = np.array(all_probs)
    fpr, tpr, thresholds = roc_curve(all_true, all_probs)
    roc_auc = auc(fpr, tpr)
    # ROC 1000 点插值
    from scipy import interpolate
    if len(fpr) < 1000:
        f_interp = interpolate.interp1d(fpr, tpr, kind='linear', fill_value="extrapolate")
        fpr_sampled = np.linspace(0,1,1000)
        tpr_sampled = f_interp(fpr_sampled)
        thresholds_sampled = np.interp(fpr_sampled, fpr, thresholds)
    else:
        indices = np.linspace(0,len(fpr)-1,1000, dtype=int)
        fpr_sampled = fpr[indices]
        tpr_sampled = tpr[indices]
        thresholds_sampled = thresholds[indices]
    roc_data = pd.DataFrame({
        'False_Positive_Rate': fpr_sampled,
        'True_Positive_Rate': tpr_sampled,
        'Threshold': thresholds_sampled,
        'AUC':[roc_auc]*len(fpr_sampled)
    })
    roc_excel_path = os.path.join(save_dir,'ROC_Curve_1000_Points.xlsx')
    roc_data.to_excel(roc_excel_path,index=False)
    print(f"ROC数据已保存: {roc_excel_path}")
    # 阈值固定为 0.879
    optimal_threshold = 0.879
    all_preds = (all_probs >= optimal_threshold).astype(np.uint8)
    # 精度指标
    precision, recall, f1, _ = precision_recall_fscore_support(all_true, all_preds, average='binary', zero_division=0)
    accuracy = (all_true == all_preds).mean()
    conf_matrix = confusion_matrix(all_true, all_preds)
    if conf_matrix.shape == (2,2):
        tn, fp, fn, tp = conf_matrix.ravel()
        iou = tp / (tp+fp+fn) if (tp+fp+fn)>0 else 0
    else:
        iou = 0
    metrics_data = pd.DataFrame({
        'Metric':['AUC','Accuracy','Precision','Recall','F1-Score','IoU'],
        'Value':[roc_auc, accuracy, precision, recall, f1, iou]
    })
    metrics_excel_path = os.path.join(save_dir,'Evaluation_Metrics.xlsx')
    metrics_data.to_excel(metrics_excel_path,index=False)
    print(f"评估指标已保存: {metrics_excel_path}")
    # 绘制ROC
    plt.figure(figsize=(10,8))
    plt.plot(fpr_sampled,tpr_sampled,color='#E74C3C',linewidth=2.5,label=f'ROC curve (AUC={roc_auc:.4f})')
    plt.plot([0,1],[0,1],color='#3498DB',linestyle='--',linewidth=2,alpha=0.7,label='Random classifier')
    plt.xlim([0.0,1.0]); plt.ylim([0.0,1.05])
    plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='lower right', fontsize=11)
    roc_plot_path = os.path.join(save_dir,'ROC_Curve.png')
    plt.savefig(roc_plot_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"ROC图已保存: {roc_plot_path}")
    return roc_data, metrics_data, roc_auc

# ==============================
# 7. 可视化预测
# ==============================
def visualize_predictions(model, test_loader, device, save_dir='results', num_samples=5):
    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    cmap = np.array([[0,0,0],[255,255,255]],dtype=np.uint8)
    optimal_threshold = 0.879
    with torch.no_grad():
        for i,(imgs,masks) in enumerate(test_loader):
            if i>=num_samples:
                break
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = F.softmax(outputs, dim=1)
            pore_probs = probs[:,1,:,:].cpu().numpy()[0]
            preds = (pore_probs >= optimal_threshold).astype(np.uint8)
            true_mask = masks.numpy()[0,0]
            true_bin = (true_mask>0).astype(np.uint8)
            true_rgb = cmap[true_bin]
            pred_rgb = cmap[preds]
            comparison = np.concatenate([true_rgb, pred_rgb], axis=1)
            output_path = os.path.join(save_dir,f'comparison_{i:03d}.png')
            Image.fromarray(comparison.astype(np.uint8)).save(output_path)
    print(f"预测结果可视化已保存到: {save_dir}")

# ==============================
# 8. 主函数
# ==============================
def main():
    data_path = r'D:\transunet-env-test'
    batch_size = 4
    num_epochs = 50
    input_size = (320,320)
    results_dir = 'results'
    os.makedirs(results_dir, exist_ok=True)
    try:
        model, train_loader, val_loader, test_loader, dataset = setup_data_and_model(data_path,batch_size,input_size)
        print(f"数据集大小: {len(dataset)}, 训练集: {len(train_loader.dataset)}, 验证集: {len(val_loader.dataset)}, 测试集: {len(test_loader.dataset)}")
        train_loss_history, val_loss_history = train_model(model,train_loader,val_loader,num_epochs)
        model_path = os.path.join(results_dir,'transunet_lite_final.pth')
        torch.save(model.state_dict(), model_path)
        print(f"模型已保存: {model_path}")
        # 绘制训练曲线
        plt.figure(figsize=(10,6))
        plt.plot(train_loss_history,label='Training Loss')
        plt.plot(val_loss_history,label='Validation Loss')
        plt.xlabel('Epoch'); plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend(); plt.grid(True)
        plt.savefig(os.path.join(results_dir,'training_curve.png'),dpi=300,bbox_inches='tight')
        plt.show()
        # ROC & Metrics
        roc_data, metrics_data, auc_value = generate_roc_analysis(model,test_loader,device,results_dir)
        # 可视化预测
        visualize_predictions(model,test_loader,device,results_dir)
        print("\n" + "="*60)
        print("程序执行完成！")
        print(f"结果文件保存在: {os.path.abspath(results_dir)}")
        print(f"最终模型AUC: {auc_value:.4f}")
        print("="*60)
    except Exception as e:
        print(f"程序执行出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
