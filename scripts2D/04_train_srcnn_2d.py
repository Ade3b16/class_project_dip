import sys
import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Fix pathing so it can find the core and models folders
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.dataset import DIV2KDataset
from core.metrics import calculate_metrics
from models.srcnn_2d import SRCNN

def train():
    # Config
    EPOCHS = 50
    BATCH_SIZE = 16 # SRCNN is very lightweight, batch 16 is safe on almost any GPU
    SCALE = 4
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training SRCNN on: {DEVICE}")
    
    train_ds = DIV2KDataset('data/DIV2K/HR_train', scale_factor=SCALE, is_training=True)
    val_ds = DIV2KDataset('data/DIV2K/HR_valid', scale_factor=SCALE, is_training=False)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1)

    model = SRCNN().to(DEVICE)
    # L1 Loss is standard for SR now (sharper edges than MSE)
    criterion = nn.L1Loss() 
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    history = []
    os.makedirs('results', exist_ok=True)
    os.makedirs('checkpoints', exist_ok=True)

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        for lr, hr in train_loader:
            lr, hr = lr.to(DEVICE), hr.to(DEVICE)
            
            # SRCNN strictly requires the input to be pre-upsampled to the target size
            inp = torch.nn.functional.interpolate(lr, scale_factor=SCALE, mode='bicubic', align_corners=False)
            
            optimizer.zero_grad()
            out = model(inp)
            loss = criterion(out, hr)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation
        model.eval()
        val_psnr = 0
        with torch.no_grad():
            for lr, hr in val_loader:
                lr, hr = lr.to(DEVICE), hr.to(DEVICE)
                inp = torch.nn.functional.interpolate(lr, scale_factor=SCALE, mode='bicubic', align_corners=False)
                sr = model(inp)
                
                # Calculate metrics
                p, _ = calculate_metrics(sr.squeeze(0), hr.squeeze(0))
                val_psnr += p
        
        avg_psnr = val_psnr/len(val_loader)
        avg_loss = train_loss/len(train_loader)
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {avg_loss:.4f} | PSNR: {avg_psnr:.2f} dB")

        history.append({'epoch': epoch+1, 'train_loss': avg_loss, 'val_psnr': avg_psnr})
        
        # Log to CSV
        pd.DataFrame(history).to_csv('results/02_srcnn_training_log.csv', index=False)

    # Save the final weights
    torch.save(model.state_dict(), 'checkpoints/srcnn_final.pth')
    print("Training complete. Weights saved to checkpoints/srcnn_final.pth")

if __name__ == "__main__":
    train()