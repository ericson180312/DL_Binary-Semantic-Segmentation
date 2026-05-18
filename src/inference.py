"""
inference.py
    負責在測試集上進行推論
    自動依序載入 UNet 與 ResNet34_UNet 的權重與各自的測試清單，並產出兩份 CSV
    (assisted with AI)
"""

import os
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader

# 匯入模型
from models.unet import UNet
from models.resnet34_unet import ResNet34_UNet

# 引入 albumentations
import albumentations as A
from albumentations.pytorch import ToTensorV2

from oxford_pet import ensure_dataset_exists
import gdown

def rle_encode(mask):
    pixels = mask.flatten(order='F')
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)

class OxfordPetTestDataset(Dataset):
    def __init__(self, data_dir, test_file, transforms=None):
        self.image_dir = os.path.join(data_dir, 'images')
        self.transforms = transforms
        with open(test_file, 'r') as f:
            self.filenames = [line.strip() for line in f.readlines() if line.strip()]

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        img_path = os.path.join(self.image_dir, f"{filename}.jpg")
        
        # Albumentations 預期輸入格式為 Numpy Array
        image_np = np.array(Image.open(img_path).convert("RGB"))
        original_size = (image_np.shape[1], image_np.shape[0])
        
        if self.transforms is not None:
            augmented = self.transforms(image=image_np)
            image_tensor = augmented['image']
        else:
            image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
        
        return image_tensor, filename, original_size

def run_inference(model, model_name, weight_path, output_csv, test_loader, device):
    print(f"\n==========================================")
    print(f"開始進行 {model_name} 的推論...")
    print(f"==========================================")
    
    if os.path.exists(weight_path):
        state_dict = torch.load(weight_path, map_location=device)
        # 自動處理 DataParallel 遺留的 'module.' 前綴
        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(new_state_dict)
        print(f"成功載入權重: {weight_path}")
    else:
        print(f"找不到模型權重檔: {weight_path}，將跳過此模型。")
        return
        
    model.eval()
    submission_data = []
    
    with torch.no_grad():
        for image_tensor, filename_tuple, original_size in test_loader:
            image_tensor = image_tensor.to(device)
            filename = filename_tuple[0]
            orig_w, orig_h = original_size[0].item(), original_size[1].item()
            
            outputs = model(image_tensor)
            preds_binary = (torch.sigmoid(outputs) > 0.5).float()
            pred_mask_np = preds_binary.squeeze().cpu().numpy()
            
            pred_mask_img = Image.fromarray((pred_mask_np * 255).astype(np.uint8))
            pred_mask_orig = pred_mask_img.resize((orig_w, orig_h), resample=Image.NEAREST)
            pred_mask_orig_np = (np.array(pred_mask_orig) > 0).astype(np.uint8)
            
            rle_string = rle_encode(pred_mask_orig_np)
            submission_data.append({'image_id': filename, 'encoded_mask': rle_string})
            
    df = pd.DataFrame(submission_data)
    df.to_csv(output_csv, index=False)
    print(f"推論完成。{model_name} 提交檔已儲存至: {output_csv}")

# ==========================================
# 更新：使用 gdown 進行穩健下載
# ==========================================
def download_file_from_google_drive(file_id, destination):
    """
    使用 gdown 下載 Google Drive 檔案，自動處理大檔案警告
    """
    print(f"📥 正在從 Google Drive 下載權重檔至 {destination}...")
    # gdown 支援直接吃 id
    gdown.download(id=file_id, output=destination, quiet=False)
    print("✅ 下載完成！\n")

def ensure_model_weights(models_config):
    """
    檢查清單中的模型權重是否存在，若不存在則觸發下載
    """
    os.makedirs('../saved_models', exist_ok=True)
    
    for m in models_config:
        weight_path = m['weight']
        file_id = m.get('gdrive_id')
        
        if not os.path.exists(weight_path):
            if file_id:
                print(f"⚠️ 找不到 {m['name']} 的權重檔，準備啟動自動下載...")
                download_file_from_google_drive(file_id, weight_path)
            else:
                print(f"❌ 找不到 {m['name']} 的權重，且未提供 Google Drive ID！")
        else:
            print(f"✅ {m['name']} 權重檔已存在於 {weight_path}，跳過下載。")

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用設備: {device}")
    
    data_dir = '../dataset/oxford-iiit-pet'
    
    # ==========================================
    # 執行自動下載檢查
    # ==========================================
    ensure_dataset_exists(data_dir)

    val_transforms = A.Compose([
        A.Resize(256, 256), 
        A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)), 
        ToTensorV2()
    ])

    # ----------------------------------------
    # 在這裡填入你剛剛取得的 Google Drive File ID
    # ----------------------------------------
    models_to_test = [
        {
            "name": "UNet",
            "model": UNet(in_channels=3, out_classes=1).to(device),
            "weight": "../saved_models/unet_best.pth",
            "csv": "../unet_submission.csv",
            "test_file": "./test_unet.txt",
            "gdrive_id": "1LtsWt_R79JOt_CQXhBjSXp1EW3rtxVUY" # <--- 修改這裡
        },
        {
            "name": "ResNet34_UNet",
            "model": ResNet34_UNet(in_channels=3, out_classes=1).to(device),
            "weight": "../saved_models/resnet34_unet_best.pth",
            "csv": "../resnet34_unet_submission.csv",
            "test_file": "./test_res_unet.txt",
            "gdrive_id": "1Pbwxlyc8ASvfdaHh5L71NhuBqw2fwBWA" # <--- 修改這裡
        }
    ]
    
    # 執行權重下載檢查
    print("\n==========================================")
    print("檢查模型權重檔狀態...")
    print("==========================================")
    ensure_model_weights(models_to_test)

    # 依序執行推論
    for m in models_to_test:
        print(f"\n準備載入 {m['name']} 的測試資料清單: {m['test_file']}")
        
        # 針對當前模型建立專屬的 Dataset 與 DataLoader
        test_dataset = OxfordPetTestDataset(data_dir=data_dir, test_file=m['test_file'], transforms=val_transforms)
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
        
        # 傳入專屬的 DataLoader 進行推論
        run_inference(m['model'], m['name'], m['weight'], m['csv'], test_loader, device)

if __name__ == '__main__':
    main()