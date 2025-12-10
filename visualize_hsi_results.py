import argparse
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
import os

def normalize_img(img):
    """将图像归一化到 [0,1] 区间"""
    img_min, img_max = img.min(), img.max()
    if img_max > img_min:
        return (img - img_min) / (img_max - img_min)
    else:
        return np.zeros_like(img)

def load_mat_file(path):
    """自动识别 mat 文件中的主变量"""
    data = sio.loadmat(path)
    for key in data.keys():
        if not key.startswith('__'):
            return data[key]
    raise ValueError(f"未找到有效数据变量，请检查 {path}")

def save_fig(fig, save_dir, name):
    """保存图像到指定目录"""
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, name)
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"已保存图像: {save_path}")

def show_and_save_detect_map(detect_map, save_dir):
    detect_map = normalize_img(detect_map)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(detect_map, cmap='jet')
    ax.set_title('Detection Map')
    ax.axis('off')
    fig.colorbar(im, ax=ax, label='Anomaly Score')
    save_fig(fig, save_dir, 'detect_map.png')

def show_and_save_reconstructed(reconstructed, save_dir, band_indices=(50, 30, 10)):
    """保存重建数据伪彩色图像"""
    h, w, c = reconstructed.shape
    band_indices = [b for b in band_indices if b < c]
    rgb = np.stack([reconstructed[:, :, b] for b in band_indices], axis=-1)
    rgb = normalize_img(rgb)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(rgb)
    ax.set_title(f'Reconstructed Data (bands {band_indices})')
    ax.axis('off')
    save_fig(fig, save_dir, 'reconstructed_rgb.png')

def show_and_save_residual(original, reconstructed, save_dir, band=50):
    """保存残差热力图"""
    residual = np.abs(original - reconstructed)
    if band >= residual.shape[2]:
        band = residual.shape[2] // 2
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(residual[:, :, band], cmap='jet')
    ax.set_title(f'Residual Map (band {band})')
    ax.axis('off')
    fig.colorbar(im, ax=ax, label='|Original - Reconstructed|')
    save_fig(fig, save_dir, f'residual_band{band}.png')


if __name__ == '__main__':
    # === 命令行参数 ===
    parser = argparse.ArgumentParser(description='可视化 detectmap 和 reconstructed_data 并保存结果')
    parser.add_argument('--result_dir', type=str, required=True,
                        help='结果文件夹路径，例如 ./result/DirectNet_batch_size_100_epoch_50_...')
    parser.add_argument('--bands', type=int, nargs=3, default=[50, 30, 10],
                        help='伪彩色显示的RGB波段 (默认: 50 30 10)')
    args = parser.parse_args()

    result_dir = os.path.abspath(args.result_dir)
    print(f"使用结果目录: {result_dir}")

    detect_path = os.path.join(result_dir, 'detectmap.mat')
    reconstructed_path = os.path.join(result_dir, 'reconstructed_data.mat')
    original_path = './data/Pavia.mat'
    save_dir = os.path.join(result_dir, 'visual_results')
    os.makedirs(save_dir, exist_ok=True)

    # === 加载与保存 ===
    if os.path.exists(detect_path):
        detect_map = load_mat_file(detect_path)
        show_and_save_detect_map(detect_map, save_dir)
    else:
        print(f' 未找到 {detect_path}')

    if os.path.exists(reconstructed_path):
        reconstructed = load_mat_file(reconstructed_path)
        if reconstructed.ndim == 3:
            show_and_save_reconstructed(reconstructed, save_dir, band_indices=args.bands)
        else:
            print('reconstructed_data 不是三维数据，跳过伪彩色显示')
    else:
        print(f'未找到 {reconstructed_path}')

    if os.path.exists(original_path):
        original = load_mat_file(original_path)
        if original.shape == reconstructed.shape:
            show_and_save_residual(original, reconstructed, save_dir)
        else:
            print('original_data 与 reconstructed_data 尺寸不匹配，跳过残差图')
    else:
        print(f'未找到 {original_path}')
