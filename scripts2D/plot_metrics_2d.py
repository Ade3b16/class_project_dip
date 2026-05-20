import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_learning_curves():
    os.makedirs('results/visuals', exist_ok=True)
    
    # 1. Load the data
    try:
        unet_df = pd.read_csv('results/2d_learned/02_unet_training_log.csv')
        srcnn_df = pd.read_csv('results/02_srcnn_training_log.csv')
    except FileNotFoundError:
        print("Error: Could not find CSV logs. Did both models finish training?")
        return

    # 2. Plot Validation PSNR (The most important metric)
    plt.figure(figsize=(10, 6))
    plt.plot(unet_df['epoch'], unet_df['val_psnr'], label='2D U-Net', linewidth=2, color='blue')
    plt.plot(srcnn_df['epoch'], srcnn_df['val_psnr'], label='SRCNN', linewidth=2, color='orange')
    
    # Add a dashed line for the Bicubic baseline (adjust to your exact baseline score)
    plt.axhline(y=26.66, color='red', linestyle='--', label='Bicubic Baseline (26.66 dB)')

    plt.title('Validation PSNR Over 50 Epochs (DIV2K x4)')
    plt.xlabel('Epoch')
    plt.ylabel('PSNR (dB)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('results/visuals/psnr_learning_curve.png', dpi=300)
    print("Saved PSNR curve to results/visuals/psnr_learning_curve.png")

    # 3. Plot Training Loss
    plt.figure(figsize=(10, 6))
    plt.plot(unet_df['epoch'], unet_df['train_loss'], label='2D U-Net Loss', color='blue')
    plt.plot(srcnn_df['epoch'], srcnn_df['train_loss'], label='SRCNN Loss', color='orange')
    
    plt.title('Training Loss (L1) Over 50 Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('L1 Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('results/visuals/training_loss_curve.png', dpi=300)
    print("Saved Loss curve to results/visuals/training_loss_curve.png")

if __name__ == "__main__":
    plot_learning_curves()