import os
import random
import numpy as np
from glob import glob
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ----------------------------
# 1. 环境初始化
# ----------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'使用设备: {device}')

# ----------------------------
# 2. 数据准备
# ----------------------------
class SegmentationDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('L')
        mask = Image.open(self.mask_paths[idx]).convert('L')

        if self.transform:
            augmented = self.transform(image=np.array(img), mask=np.array(mask))
            img = augmented['image']
            mask = augmented['mask']

        img = np.array(img, dtype=np.float32) / 255.0
        mask = np.array(mask, dtype=np.int64) // 255  # 背景=0，孔隙=1

        img = torch.from_numpy(img).unsqueeze(0)  # [1,H,W]
        mask = torch.from_numpy(mask)             # [H,W]

        return img, mask

data_path = r'F:\CT\ImageJ\500个样本切片\DATA_100\排序（800挑出500）'
image_paths = sorted(glob(os.path.join(data_path, 'Images', '*.png')))
mask_paths  = sorted(glob(os.path.join(data_path, 'Masks', '*.png')))
assert len(image_paths) == len(mask_paths), '数据数量不匹配'

# 划分训练/验证/测试
num_files = len(image_paths)
indices = list(range(num_files))
random.shuffle(indices)

train_end = int(0.7 * num_files)
val_end   = train_end + int(0.15 * num_files)

train_indices = indices[:train_end]
val_indices   = indices[train_end:val_end]
test_indices  = indices[val_end:]

train_dataset = SegmentationDataset([image_paths[i] for i in train_indices],
                                    [mask_paths[i] for i in train_indices])
val_dataset   = SegmentationDataset([image_paths[i] for i in val_indices],
                                    [mask_paths[i] for i in val_indices])
test_dataset  = SegmentationDataset([image_paths[i] for i in test_indices],
                                    [mask_paths[i] for i in test_indices])

batch_size = 4
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
test_loader  = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)

# ----------------------------
# 3. CBAM模块定义
# ----------------------------
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, max(in_channels // ratio, 8), bias=False),
            nn.ReLU(),
            nn.Linear(max(in_channels // ratio, 8), in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        avg = self.fc(self.avg_pool(x).view(b, c))
        max_ = self.fc(self.max_pool(x).view(b, c))
        out = self.sigmoid(avg + max_).view(b, c, 1, 1)
        return x * out

class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.sigmoid(self.conv(out))
        return x * out

class CBAMBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.channel_att = ChannelAttention(in_channels)
        self.spatial_att = SpatialAttention()

    def forward(self, x):
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x

# ----------------------------
# 4. CBAM U-Net模型定义
# ----------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.cbam = CBAMBlock(out_ch)

    def forward(self, x):
        x = self.conv(x)
        x = self.cbam(x)
        return x

class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x

class CBAM_UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=2, filters=[32,64,128,256]):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, filters[0])
        self.enc2 = ConvBlock(filters[0], filters[1])
        self.enc3 = ConvBlock(filters[1], filters[2])
        self.enc4 = ConvBlock(filters[2], filters[3])
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(filters[3], filters[3]*2)

        self.up4 = UpBlock(filters[3]*2, filters[3])
        self.up3 = UpBlock(filters[3], filters[2])
        self.up2 = UpBlock(filters[2], filters[1])
        self.up1 = UpBlock(filters[1], filters[0])

        self.final = nn.Conv2d(filters[0], out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b, e4)
        d3 = self.up3(d4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)

        out = self.final(d1)
        return out

# ----------------------------
# 5. 训练配置
# ----------------------------
model = CBAM_UNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.999))

num_epochs = 50
patience = 10  # 提前停止耐心值
best_val_loss = np.inf
counter = 0

# ----------------------------
# 6. 训练循环
# ----------------------------
for epoch in range(num_epochs):
    model.train()
    train_loss = 0
    for imgs, masks in train_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * imgs.size(0)
    train_loss /= len(train_loader.dataset)

    # 验证
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, masks)
            val_loss += loss.item() * imgs.size(0)
    val_loss /= len(val_loader.dataset)

    print(f'Epoch [{epoch+1}/{num_epochs}]  Train Loss: {train_loss:.4f}  Val Loss: {val_loss:.4f}')

    # 提前停止
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        counter = 0
        torch.save(model.state_dict(), 'cbam_unet_soil_model.pth')
    else:
        counter += 1
        if counter >= patience:
            print(f'验证损失连续 {patience} 个周期未改善，提前停止训练。')
            break
