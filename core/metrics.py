import numpy as np
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

def calculate_metrics(sr_tensor, hr_tensor):
    """
    Converts PyTorch tensors back to numpy arrays and calculates PSNR and SSIM.
    """
    # Convert tensors to numpy arrays (H, W, C) and scale to 0-255
    sr_img = sr_tensor.cpu().numpy().transpose(1, 2, 0)
    hr_img = hr_tensor.cpu().numpy().transpose(1, 2, 0)
    
    # Clip values to ensure valid image range
    sr_img = np.clip(sr_img, 0, 1)
    hr_img = np.clip(hr_img, 0, 1)

    # Calculate metrics
    # Note: data_range is 1.0 because our tensors are normalized between 0 and 1
    psnr = compare_psnr(hr_img, sr_img, data_range=1.0)
    
    # win_size=3 is used because Set14 images can be quite small
    ssim = compare_ssim(hr_img, sr_img, data_range=1.0, channel_axis=-1, win_size=3) 

    return psnr, ssim