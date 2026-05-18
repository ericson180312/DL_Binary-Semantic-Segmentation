"""
unet.py
    定義 UNet 神經網路模型
    (assisted with AI)
"""

import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    """
    (Conv 3x3 -> BatchNorm -> ReLU) * 2
    加入 BatchNorm 可以幫助模型訓練得更快更穩定。
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_classes=1):
        """
        in_channels: 輸入影像的通道數 (RGB 為 3)
        out_classes: 輸出的類別數 (二元分割可設為 1，配合 BCEWithLogitsLoss)
        """
        super().__init__()
        
        # === Encoder (下採樣) ===
        # 每次先使用 MaxPool2d(2) 將影像的長寬砍半，接著套用 DoubleConv 將通道數翻倍
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(512, 1024))
        
        # === Decoder (上採樣) ===
        # 使用 ConvTranspose2d 進行 2x2 的上採樣 (Up-convolution)
        # 使用 ConvTranspose2d 將影像長寬放大兩倍，同時通道數減半
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(1024, 512) # 拼接後通道數為 512+512=1024
        
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(512, 256)
        
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(256, 128)
        
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up4 = DoubleConv(128, 64)
        
        # === Output (輸出層) ===
        # 使用 1x1 卷積將通道數降至預測類別數
        self.outc = nn.Conv2d(64, out_classes, kernel_size=1)

    def forward(self, x):
        # --- Encoder Path ---
        x1 = self.inc(x)        # [B, 64, H, W]
        x2 = self.down1(x1)     # [B, 128, H/2, W/2]
        x3 = self.down2(x2)     # [B, 256, H/4, W/4]
        x4 = self.down3(x3)     # [B, 512, H/8, W/8]
        x5 = self.down4(x4)     # [B, 1024, H/16, W/16] (Bottleneck)
        
        # --- Decoder Path (包含 Skip Connections) ---
        x = self.up1(x5)                     # 放大 -> [B, 512, H/8, W/8]
        x = torch.cat([x, x4], dim=1)        # 拼接 x4 -> [B, 1024, H/8, W/8]
        x = self.conv_up1(x)                 # 卷積 -> [B, 512, H/8, W/8]
        
        x = self.up2(x)                      # 放大 -> [B, 256, H/4, W/4]
        x = torch.cat([x, x3], dim=1)        # 拼接 x3 -> [B, 512, H/4, W/4]
        x = self.conv_up2(x)                 # 卷積 -> [B, 256, H/4, W/4]
        
        x = self.up3(x)                      # 放大 -> [B, 128, H/2, W/2]
        x = torch.cat([x, x2], dim=1)        # 拼接 x2 -> [B, 256, H/2, W/2]
        x = self.conv_up3(x)                 # 卷積 -> [B, 128, H/2, W/2]
        
        x = self.up4(x)                      # 放大 -> [B, 64, H, W]
        x = torch.cat([x, x1], dim=1)        # 拼接 x1 -> [B, 128, H, W]
        x = self.conv_up4(x)                 # 卷積 -> [B, 64, H, W]
        
        # --- Output Path ---
        logits = self.outc(x)                # [B, out_classes, H, W]
        return logits

# === 測試模型維度是否正確 ===
if __name__ == "__main__":
    # 建立一個測試用的隨機 Tensor (Batch size=2, Channels=3, H=256, W=256)
    x = torch.randn(2, 3, 256, 256)
    model = UNet(in_channels=3, out_classes=1)
    preds = model(x)
    
    print(f"輸入大小: {x.shape}")
    print(f"輸出大小: {preds.shape}") # 預期為 torch.Size([2, 1, 256, 256])