import torch
import h5py
import numpy as np
import argparse
import os
import scipy.io as io
from lib.CcVAE_Model11 import CcVAE  # 确保模型类导入路径正确

parser = argparse.ArgumentParser(description='CcVAE for fMRI inference')
parser.add_argument('--batch-size', type=int, default=32, help='input batch size')
parser.add_argument('--seed', type=int, default=1, help='random seed')
parser.add_argument('--zdim', type=int, default=256, help='latent dimension')
parser.add_argument('--test1-path', default='./data/log2_1.h5', type=str, help='test1 dataset path')
parser.add_argument('--test2-path', default='./data/log2_2.h5', type=str, help='test2 dataset path')
parser.add_argument('--z-path', type=str, default='./latent', help='latent variables save path')
parser.add_argument('--resume', type=str, default='./checkpoints/best_model.pth', help='model checkpoint path')

args = parser.parse_args()
torch.manual_seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


### 1. 数据归一化（匹配训练时的预处理）
def normalize_fmri(x):
    """
    对每个时间点的fMRI图像独立归一化，确保和训练时一致
    x: Tensor [time_points, 1, 192, 192]
    """
    x_np = x.cpu().numpy()
    normalized = []
    for t in range(x_np.shape[0]):
        img = x_np[t, 0]  # 提取单通道图像 [192, 192]
        min_val, max_val = img.min(), img.max()
        if max_val != min_val:
            img_norm = (img - min_val) / (max_val - min_val)
        else:
            img_norm = np.zeros_like(img)
        normalized.append(img_norm[np.newaxis, :, :])  # 恢复通道维度 [1, 192, 192]
    return torch.tensor(np.array(normalized), dtype=torch.float32).to(x.device)


### 2. 模型初始化与加载
model = BetaCVAE(z_dim=args.zdim, nc=1, use_contrastive=True).to(device)  # 与训练时保持use_contrastive一致

if os.path.isfile(args.resume):
    checkpoint = torch.load(args.resume, map_location=device)
    # 处理DataParallel的参数前缀
    state_dict = checkpoint.get('model_state_dict', checkpoint.get('state_dict', {}))
    if list(state_dict.keys())[0].startswith('module.'):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)
    print(f"Loaded checkpoint from {args.resume}")
else:
    raise FileNotFoundError(f"Checkpoint {args.resume} not found")


### 3. 数据加载与处理
with h5py.File(args.test1_path, 'r') as f1, h5py.File(args.test2_path, 'r') as f2:
    test1_left = f1['LeftData'][:].astype(np.float32)
    test1_right = f1['RightData'][:].astype(np.float32)
    test2_left = f2['LeftData'][:].astype(np.float32)
    test2_right = f2['RightData'][:].astype(np.float32)

# 重塑为 [num_subjects, time_intervals, 1, 192, 192]
num_subjects = 39  # 需与实际测试集一致
time_intervals = 175  # 与训练时一致
test1_left = test1_left.reshape(num_subjects, time_intervals, 1, 192, 192)
test1_right = test1_right.reshape(num_subjects, time_intervals, 1, 192, 192)
test2_left = test2_left.reshape(num_subjects, time_intervals, 1, 192, 192)
test2_right = test2_right.reshape(num_subjects, time_intervals, 1, 192, 192)

os.makedirs(args.z_path, exist_ok=True)


### 4. 逐被试提取潜在变量
for subj_idx in range(num_subjects):
    # 提取当前被试的两次扫描数据
    xL1 = torch.tensor(test1_left[subj_idx]).to(device)  # [175, 1, 192, 192]
    xR1 = torch.tensor(test1_right[subj_idx]).to(device)
    xL2 = torch.tensor(test2_left[subj_idx]).to(device)
    xR2 = torch.tensor(test2_right[subj_idx]).to(device)
    
    # 归一化（关键！匹配训练时的预处理）
    xL1 = normalize_fmri(xL1)
    xR1 = normalize_fmri(xR1)
    xL2 = normalize_fmri(xL2)
    xR2 = normalize_fmri(xR2)
    
    model.eval()
    with torch.no_grad():
        # 调用模型封装的方法获取潜在变量（兼容多GPU）
        if hasattr(model, 'module'):
            mu, logvar = model.module.get_latent_variables(xL1, xR1, xL2, xR2)
        else:
            mu, logvar = model.get_latent_variables(xL1, xR1, xL2, xR2)
    
    # 保存结果
    save_data = {
        'mu': mu.cpu().numpy(),       # [175, 256] （每个时间点的潜在变量）
        'logvar': logvar.cpu().numpy()
    }
    io.savemat(os.path.join(args.z_path, f'save_z{subj_idx}.mat'), save_data)
    print(f"Subject {subj_idx} latent variables saved (mu shape: {mu.shape})")

print("All latent variables saved successfully.")