"""
train.py
    負責訓練神經網路模型
    (assisted with AI)
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from oxford_pet import OxfordPetDataset, ensure_dataset_exists
from models.unet import UNet
from models.resnet34_unet import ResNet34_UNet

import albumentations as A
from albumentations.pytorch import ToTensorV2

import torch.optim.lr_scheduler as lr_scheduler

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # 1. 將網路輸出的 logits 通過 Sigmoid 轉換為 0~1 的機率值
        probs = torch.sigmoid(logits)
        
        # 2. 將預測與標註攤平為一維陣列 (Flatten)
        probs = probs.view(-1)
        targets = targets.view(-1)
        
        # 3. 計算交集 (Intersection)
        intersection = (probs * targets).sum()
        
        # 4. 計算 Dice Coefficient (注意分母是直接把機率值與標註值相加)
        dice = (2. * intersection + self.smooth) / (probs.sum() + targets.sum() + self.smooth)
        
        # 5. 回傳 Loss (因為優化器是找最小值，所以用 1 減去 Dice 分數)
        return 1 - dice

class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super(BCEDiceLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        # 分別計算兩種 Loss
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)
        
        # 依照權重加總
        return (self.bce_weight * bce_loss) + (self.dice_weight * dice_loss)

# ==========================================
# 定義訓練集的增強策略 (Train Transforms)
# ==========================================
train_transforms = A.Compose([
    A.Resize(256, 256), # 統一大小
    A.HorizontalFlip(p=0.5), # 50% 機率水平翻轉 (對寵物影像很安全)
    A.Affine(translate_percent=0.05, scale=(0.9, 1.1), rotate=(-15, 15), p=0.5), # 隨機平移、縮放、小角度旋轉
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5), # 隨機改變光照與顏色
    A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)), # 除以 255 縮放至 0~1
    ToTensorV2() # 轉為 PyTorch Tensor
])

# ==========================================
# 定義驗證/測試集的增強策略 (Val Transforms)
# ==========================================
val_transforms = A.Compose([
    A.Resize(256, 256), # 只能縮放，不可加入任何隨機性
    A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
    ToTensorV2()
])

def calculate_dice_score(pred, target):
    """
    計算 Dice Score
    Dice score = 2 * (number of common pixels) / (predicted img size + ground truth img size)
    """
    # 由於使用 BCEWithLogitsLoss，模型輸出為未經過激勵函數的 Logits
    # 所以必須先經過 Sigmoid 將數值壓縮到 0~1 的機率值
    pred_probs = torch.sigmoid(pred)
    
    # 將機率二值化 (大於 0.5 視為前景 1，否則視為背景 0)
    pred_binary = (pred_probs > 0.5).float()
    
    # 計算公式所需的元素
    intersection = (pred_binary * target).sum() # common pixels
    pred_size = pred_binary.sum()               # predicted img size
    gt_size = target.sum()                      # ground truth img size
    
    # 加上 1e-6 (平滑值 epsilon) 避免當影像完全沒有前景時，發生分母為零的錯誤
    dice = (2. * intersection) / (pred_size + gt_size + 1e-6)
    
    return dice.item()

def train_single_model(model_name, model, train_loader, val_loader, device, epochs, learning_rate, save_path):
    print(f"\n{'='*50}")
    print(f"開始訓練模型: {model_name}")
    print(f"{'='*50}")
    
    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    
    best_val_dice = 0.0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()            
            outputs = model(images)          
            loss = criterion(outputs, masks) 
            loss.backward()                  
            optimizer.step()                 
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_loader)
        
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                val_dice += calculate_dice_score(outputs, masks)
                
        avg_val_loss = val_loss / len(val_loader)
        avg_val_dice = val_dice / len(val_loader)
        
        print(f"Epoch [{epoch+1:02d}/{epochs:02d}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Dice: {avg_val_dice:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
        
        scheduler.step()
        
        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            torch.save(model.state_dict(), save_path)
            print(f" => 發現更高的 Dice Score。模型已儲存至 {save_path}")

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 16 
    epochs = 50 
    learning_rate = 3e-4
    
    os.makedirs('../saved_models', exist_ok=True)
    data_dir = '../dataset/oxford-iiit-pet'
    
    # ==========================================
    # 執行自動下載檢查
    # ==========================================
    ensure_dataset_exists(data_dir)

    train_dataset = OxfordPetDataset(data_dir=data_dir, split_file='./train.txt', transforms=train_transforms)
    val_dataset = OxfordPetDataset(data_dir=data_dir, split_file='./val.txt', transforms=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    # ===============================
    # 批次訓練排程清單
    # ===============================
    models_to_train = [
        {
            "name": "UNet",
            "model": UNet(in_channels=3, out_classes=1).to(device),
            "save_path": "../saved_models/unet_best.pth"
        },
        {
            "name": "ResNet34_UNet",
            "model": ResNet34_UNet(in_channels=3, out_classes=1).to(device),
            "save_path": "../saved_models/resnet34_unet_best.pth"
        }
    ]
    
    print(f"使用設備: {device}")
    
    # 依序開始訓練
    for m in models_to_train:
        train_single_model(
            model_name=m["name"],
            model=m["model"],
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=epochs,
            learning_rate=learning_rate,
            save_path=m["save_path"]
        )

if __name__ == '__main__':
    main()