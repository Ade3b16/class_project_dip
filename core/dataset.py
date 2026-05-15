import os
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import RandomCrop

# --- UTILITY FUNCTION (Shared by all 2D datasets) ---
def mod_crop(img, scale):
    w, h = img.size
    new_w = (w // scale) * scale
    new_h = (h // scale) * scale
    return img.crop((0, 0, new_w, new_h))

# --- CLASS 1: DIV2K (High Resolution Natural Images) ---
class DIV2KDataset(Dataset):
    def __init__(self, image_dir, scale_factor=4, patch_size=256, is_training=True):
        self.image_filenames = [os.path.join(image_dir, x) for x in os.listdir(image_dir) if x.endswith('.png')]
        self.scale_factor = scale_factor
        self.patch_size = patch_size
        self.is_training = is_training
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        hr_image = Image.open(self.image_filenames[idx]).convert('RGB')
        
        if self.is_training:
            hr_image = RandomCrop(self.patch_size)(hr_image)
            
        hr_image = mod_crop(hr_image, self.scale_factor)
        hr_tensor = self.to_tensor(hr_image)
        
        # Downsample to create LR
        lr_h, lr_w = hr_tensor.shape[1] // self.scale_factor, hr_tensor.shape[2] // self.scale_factor
        lr_tensor = F.interpolate(hr_tensor.unsqueeze(0), size=(lr_h, lr_w), mode='bicubic', align_corners=False).squeeze(0)
        
        return lr_tensor, hr_tensor
