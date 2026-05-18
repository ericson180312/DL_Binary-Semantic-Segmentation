"""
resnet34_unet.py
    定義 ResNet34 + UNet 神經網路模型
    (assisted with AI)
"""

import torch
import torch.nn as nn

# ==========================================
# 1. ResNet34 Encoder 相關區塊
# ==========================================
class BasicBlock(nn.Module):
    """ResNet34 的基礎殘差區塊 (Basic Block)"""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        # 第一層 3x3 卷積 (負責下採樣，若 stride=2)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # 第二層 3x3 卷積 (stride 恆為 1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 處理 Shortcut 連接 (當維度或解析度改變時進行匹配)
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
            )

    def forward(self, x):
        identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)
        return out

class ResNet34Encoder(nn.Module):
    """手刻 ResNet34 編碼器"""
    def __init__(self, in_channels=3):
        super(ResNet34Encoder, self).__init__()
        self.in_channels = 64

        # 初始層: 7x7 Conv -> BN -> ReLU -> 3x3 MaxPool
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ResNet34 的 4 個主要 Layer
        self.layer1 = self._make_layer(BasicBlock, 64, 3, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 128, 4, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, 6, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, 3, stride=2)

    def _make_layer(self, block, out_channels, blocks, stride):
        layers = []
        layers.append(block(self.in_channels, out_channels, stride))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        # 提取不同層級的特徵供 Decoder 進行 Skip Connection
        x0 = self.relu(self.bn1(self.conv1(x)))  # [B, 64, H/2, W/2]
        x1 = self.maxpool(x0)
        x1 = self.layer1(x1)                     # [B, 64, H/4, W/4]
        x2 = self.layer2(x1)                     # [B, 128, H/8, W/8]
        x3 = self.layer3(x2)                     # [B, 256, H/16, W/16]
        x4 = self.layer4(x3)                     # [B, 512, H/32, W/32]
        return x0, x1, x2, x3, x4

# ==========================================
# 2. CBAM (Convolutional Block Attention Module)
# ==========================================
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(x_cat)
        return self.sigmoid(out)

class CBAM(nn.Module):
    """結合通道注意力與空間注意力的 CBAM 模組"""
    def __init__(self, in_channels, reduction_ratio=16, spatial_kernel=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_channels, reduction_ratio)
        self.sa = SpatialAttention(spatial_kernel)

    def forward(self, x):
        out = x * self.ca(x)
        out = out * self.sa(out)
        return out

# ==========================================
# 3. UNet Decoder 與 最終模型組裝
# ==========================================
class DecoderBlock(nn.Module):
    """Decoder 區塊：包含 Upsample, Concat, Conv, BN, ReLU, CBAM"""
    def __init__(self, in_channels, skip_channels, out_channels):
        super(DecoderBlock, self).__init__()
        # 使用轉置卷積進行上採樣
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        
        # 卷積層 (負責處理上採樣後的特徵與 Skip Connection 特徵的結合)
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 加入 CBAM 注意力機制
        self.cbam = CBAM(out_channels)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            # 將 Encoder 傳來的特徵進行拼接
            x = torch.cat([x, skip], dim=1)
        
        x = self.conv(x)
        x = self.cbam(x)
        return x

class ResNet34_UNet(nn.Module):
    """ResNet34 (Encoder) + UNet (Decoder) 完整架構"""
    def __init__(self, in_channels=3, out_classes=1):
        super(ResNet34_UNet, self).__init__()
        self.encoder = ResNet34Encoder(in_channels)
        
        # Decoder 區塊
        # 參數: in_channels (來自上一層), skip_channels (來自 Encoder), out_channels (輸出)
        self.up1 = DecoderBlock(512, 256, 256)
        self.up2 = DecoderBlock(256, 128, 128)
        self.up3 = DecoderBlock(128, 64, 64)
        
        # up4 對應的 skip (x0) 通道數為 64
        self.up4 = DecoderBlock(64, 64, 64)
        
        # 由於經過 up4 後解析度為 H/2，需要再做一次上採樣回到 H
        self.final_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.final_conv = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # 輸出層: 轉換為指定的類別數 (二元分割為 1)
        self.outc = nn.Conv2d(32, out_classes, kernel_size=1)

    def forward(self, x):
        # --- Encoder Path ---
        x0, x1, x2, x3, x4 = self.encoder(x)
        
        # --- Decoder Path ---
        d1 = self.up1(x4, x3)  # 512 -> up(256) + skip(256) -> conv(256)
        d2 = self.up2(d1, x2)  # 256 -> up(128) + skip(128) -> conv(128)
        d3 = self.up3(d2, x1)  # 128 -> up(64) + skip(64) -> conv(64)
        d4 = self.up4(d3, x0)  # 64 -> up(64) + skip(64) -> conv(64)
        
        # --- Final Upsampling to original size ---
        d5 = self.final_up(d4) # 64 -> up(32)
        d5 = self.final_conv(d5)
        
        # --- Output ---
        logits = self.outc(d5)
        return logits

# ==========================================
# 測試模組 (開發時可直接執行此腳本檢查維度)
# ==========================================
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ResNet34_UNet(in_channels=3, out_classes=1).to(device)
    
    # 建立一筆測試用的假資料 (Batch=2, Channel=3, 256x256)
    dummy_input = torch.randn(2, 3, 256, 256).to(device)
    output = model(dummy_input)
    
    print("模型建立成功！")
    print(f"輸入維度: {dummy_input.shape}")
    print(f"輸出維度: {output.shape}")  # 預期為 [2, 1, 256, 256]