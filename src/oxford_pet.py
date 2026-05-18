"""
oxford_pet.py
    將原始的圖片和標註檔案載入
    並轉換成神經網路模型可以運算的Tensor格式
    (assisted with AI)
"""

import os
import urllib.request
import tarfile
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# ==========================================
# 新增：自動下載與解壓縮資料集的功能
# ==========================================
def ensure_dataset_exists(data_dir):
    """
    檢查資料集是否存在，若否則從官方網站自動下載並解壓縮。
    """
    images_dir = os.path.join(data_dir, 'images')
    trimaps_dir = os.path.join(data_dir, 'annotations', 'trimaps')

    # 如果兩個核心資料夾都存在，代表已經下載過了
    if os.path.exists(images_dir) and os.path.exists(trimaps_dir):
        print(f"系統偵測到資料集已存在於 {data_dir}，跳過下載。")
        return

    print(f"找不到資料集，準備自動從官方伺服器下載至 {data_dir}...")
    os.makedirs(data_dir, exist_ok=True)

    urls = {
        "images.tar.gz": "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz",
        "annotations.tar.gz": "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz"
    }

    # 簡單的下載進度條顯示
    def download_progress(count, block_size, total_size):
        percent = min(int(count * block_size * 100 / total_size), 100)
        print(f"\r下載進度: {percent}%", end='')

    for filename, url in urls.items():
        filepath = os.path.join(data_dir, filename)
        
        # 下載檔案
        if not os.path.exists(filepath):
            print(f"\n正在下載 {filename} (這可能需要幾分鐘，請耐心等候)...")
            urllib.request.urlretrieve(url, filepath, reporthook=download_progress)
            print() # 換行
        
        # 解壓縮檔案
        print(f"正在解壓縮 {filename}...")
        with tarfile.open(filepath, 'r:gz') as tar:
            tar.extractall(path=data_dir)
        
        # 解壓縮後刪除 .tar.gz 節省硬碟空間
        os.remove(filepath)
        
    print("資料集自動下載與解壓縮完成\n")


class OxfordPetDataset(Dataset):
    def __init__(self, data_dir, split_file, transforms=None):
        """
        初始化 Dataset
        :param data_dir: 資料集根目錄
        :param split_file: 切分檔路徑 (train.txt 或 val.txt)
        :param transforms: Albumentations 的轉換流程
        """
        self.data_dir = data_dir
        self.image_dir = os.path.join(data_dir, 'images')
        self.mask_dir = os.path.join(data_dir, 'annotations', 'trimaps')
        self.transforms = transforms
        
        with open(split_file, 'r') as f:
            self.filenames = [line.strip() for line in f.readlines() if line.strip()]

    def __len__(self):
        return len(self.filenames)
    
    def __getitem__(self, idx):
        filename = self.filenames[idx]
        img_path = os.path.join(self.image_dir, f"{filename}.jpg")
        mask_path = os.path.join(self.mask_dir, f"{filename}.png")
        
        # Albumentations 預期輸入為 Numpy Array
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path))
        
        # 執行二元遮罩轉換：1 視為前景(1)，2與3視為背景(0)
        binary_mask = np.where(mask == 1, 1, 0).astype(np.float32)
        
        # 套用同步的資料增強
        if self.transforms is not None:
            augmented = self.transforms(image=image, mask=binary_mask)
            image = augmented['image']
            mask = augmented['mask']
            
        # 增加 Channel 維度給 Mask，使其形狀從 [H, W] 變為 [1, H, W]
        if not isinstance(mask, torch.Tensor):
            mask = torch.from_numpy(mask)
            
        # 確保 mask 有 channel 維度 [1, H, W]
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
            
        return image, mask

# ==========================================
# 測試區塊 (可以直接執行這個檔案來檢查是否成功)
# ==========================================
if __name__ == "__main__":
    DATA_DIR = '../dataset/oxford-iiit-pet'
    TRAIN_TXT = './train.txt'  
    
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    
    # 建立一個基礎的測試轉換
    test_transforms = A.Compose([
        A.Resize(256, 256),
        ToTensorV2()
    ])

    try:
        train_dataset = OxfordPetDataset(data_dir=DATA_DIR, split_file=TRAIN_TXT, transforms=test_transforms)
        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
        images, masks = next(iter(train_loader))
        
        print("DataLoader 測試成功")
        print(f"影像 Batch 形狀: {images.shape}")  # 預期: [4, 3, 256, 256]
        print(f"遮罩 Batch 形狀: {masks.shape}")   # 預期: [4, 1, 256, 256]
        print(f"遮罩內的唯一數值: {torch.unique(masks)}") # 預期: tensor([0., 1.])
    except Exception as e:
        print(f"測試失敗，請檢查路徑與檔案是否存在。錯誤訊息: {e}")