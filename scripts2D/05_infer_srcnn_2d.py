import torch
import matplotlib.pyplot as plt
import os
import sys
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Fix pathing for the lab machine
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.dataset import DIV2KDataset
from core.metrics import calculate_metrics
from models.srcnn import SRCNN

def infer():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SCALE = 4
    
    val_ds = DIV2KDataset('data/DIV2K/HR_valid', scale_factor=SCALE, is_training=False)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    model = SRCNN().to(DEVICE)
    # Load the weights you just finished training!
    model.load_state_dict(torch.load('checkpoints/srcnn_final.pth', weights_only=True))
    model.eval()

    os.makedirs('results/visuals', exist_ok=True)
    print("Running SRCNN Inference...")

    with torch.no_grad():
        for i, (lr, hr) in enumerate(val_loader):
            if i >= 3: break # Just grab the first 3 images
            
            lr, hr = lr.to(DEVICE), hr.to(DEVICE)
            inp = F.interpolate(lr, scale_factor=SCALE, mode='bicubic', align_corners=False)
            sr = model(inp)
            
            psnr, _ = calculate_metrics(sr.squeeze(0), hr.squeeze(0))

            # Convert for Matplotlib
            bic_vis = inp.squeeze(0).cpu().numpy().transpose(1, 2, 0).clip(0, 1)
            sr_vis = sr.squeeze(0).cpu().numpy().transpose(1, 2, 0).clip(0, 1)
            hr_vis = hr.squeeze(0).cpu().numpy().transpose(1, 2, 0).clip(0, 1)

            plt.figure(figsize=(15, 5))
            plt.subplot(1, 3, 1)
            plt.title("Bicubic Input")
            plt.imshow(bic_vis)
            plt.axis('off')

            plt.subplot(1, 3, 2)
            plt.title(f"SRCNN (PSNR: {psnr:.2f})")
            plt.imshow(sr_vis)
            plt.axis('off')

            plt.subplot(1, 3, 3)
            plt.title("Ground Truth")
            plt.imshow(hr_vis)
            plt.axis('off')

            plt.tight_layout()
            plt.savefig(f'results/visuals/srcnn_comparison_{i}.png')
            print(f"Saved results/visuals/srcnn_comparison_{i}.png")

if __name__ == "__main__":
    infer()