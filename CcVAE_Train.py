from __future__ import print_function
import argparse
import torch
from CcVAE_Model import CcVAE, PairedBrainDataset, kaiming_init
import torch.utils.data
from torch import nn, optim
from torch.nn import functional as F
from torchvision.utils import save_image
import matplotlib.pyplot as plt
import os
import scipy.io as sio
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import pandas as pd
import h5py
from tqdm import tqdm
import numpy as np
from sklearn.manifold import TSNE
from torch.utils.data import Sampler
import random


parser = argparse.ArgumentParser(description='CcVAE for fMRI with contrastive learning')
parser.add_argument('--batch-size', type=int, default=32, metavar='N', help='input batch size')
parser.add_argument('--epochs', type=int, default=300, metavar='N', help='number of epochs to train')
parser.add_argument('--seed', type=int, default=1, metavar='S', help='random seed')
parser.add_argument('--log-interval', type=int, default=10, metavar='N', help='logging interval')
parser.add_argument('--zdim', type=int, default=256, metavar='N', help='latent dimension')
parser.add_argument('--vae-beta', default=20, type=float, help='beta for KL-term')
parser.add_argument('--lr', default=5e-5, type=float, help='learning rate')
parser.add_argument('--beta1', default=0.9, type=float, help='Adam beta1')
parser.add_argument('--beta2', default=0.999, type=float, help='Adam beta2')
parser.add_argument('--grad-clip', default=1.0, type=float, help='gradient clipping')
parser.add_argument('--contrast-weight', type=float, default=5, help='contrastive loss weight')
parser.add_argument('--temperature', type=float, default=0.5, help='contrastive temperature')
parser.add_argument('--data-path', default='.', type=str, help='path to dataset')
parser.add_argument('--Output-path', default='./data/', type=str, help='path to save results')
parser.add_argument('--early-stopping', default=True, type=bool, help='enable early stopping')
parser.add_argument('--patience', default=50, type=int, help='early stopping patience')
parser.add_argument('--min-delta', default=1e-4, type=float, help='minimum delta for early stopping')
parser.add_argument('--subjects-per-batch', type=int, default=10, help='每个batch中的被试数量')
parser.add_argument('--samples-per-subject', type=int, default=8, help='每个被试的样本数量')

args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 创建输出目录
os.makedirs(args.Output_path, exist_ok=True)
os.makedirs(f"{args.Output_path}/checkpoints", exist_ok=True)
os.makedirs(f"{args.Output_path}/figures", exist_ok=True)
os.makedirs(f"{args.Output_path}/logs", exist_ok=True)

writer = SummaryWriter(f"{args.Output_path}/tensorboard")


# 对比学习采样器
class ContrastiveSampler(Sampler):
    def __init__(self, dataset, subjects_per_batch=8, samples_per_subject=4):
        self.dataset = dataset
        self.subjects_per_batch = subjects_per_batch
        self.samples_per_subject = samples_per_subject
        self.time_points = dataset.time_points_per_subject
        self.num_subjects = len(dataset)

    def __iter__(self):
        subject_indices = list(range(self.num_subjects))
        random.shuffle(subject_indices)
        batch = []
        for subject_idx in subject_indices:
            for _ in range(self.samples_per_subject):
                time_idx = random.randint(0, self.time_points - 1)
                batch.append( (subject_idx, time_idx) )
            if len(batch) >= self.subjects_per_batch * self.samples_per_subject:
                random.shuffle(batch)
                yield batch[:self.subjects_per_batch * self.samples_per_subject]
                batch = []
        if batch:
            yield batch

    def __len__(self):
        return (self.num_subjects * self.samples_per_subject) // (self.subjects_per_batch * self.samples_per_subject)


# 数据集包装器
class ContrastiveDatasetWrapper:
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
        self.transform = base_dataset.transform  # 继承基础数据集的变换

    def __getitem__(self, index):
        subject_idx, time_idx = index
        xL1 = self.base_dataset.left1[subject_idx, time_idx]
        xR1 = self.base_dataset.right1[subject_idx, time_idx]
        xL2 = self.base_dataset.left2[subject_idx, time_idx]
        xR2 = self.base_dataset.right2[subject_idx, time_idx]
        if self.transform:
            xL1 = self.transform(xL1)
            xR1 = self.transform(xR1)
            xL2 = self.transform(xL2)
            xR2 = self.transform(xR2)
        return xL1, xR1, xL2, xR2, subject_idx

    def __len__(self):
        return len(self.base_dataset) * self.base_dataset.time_points_per_subject


# 对比损失函数（InfoNCE）
def contrastive_loss(features, subject_idx, temperature=0.5, eps=1e-8):
    batch_size = features.size(0)
    features = F.normalize(features, dim=1)
    sim_matrix = torch.matmul(features, features.T) / temperature
    mask = (subject_idx.unsqueeze(0) == subject_idx.unsqueeze(1)).float()
    mask.fill_diagonal_(0)
    pos_count = mask.sum(dim=1, keepdim=True).clamp(min=1)
    exp_sim = torch.exp(sim_matrix)
    pos_sim = (sim_matrix * mask).sum(dim=1, keepdim=True) / pos_count
    denominator = torch.log(exp_sim.sum(dim=1, keepdim=True) + eps)
    loss = (-pos_sim + denominator).mean()
    pos_avg = (sim_matrix * mask).sum() / (mask.sum() + eps)
    neg_avg = (sim_matrix * (1 - mask)).sum() / ((1 - mask).sum() + eps)
    return loss, pos_avg.item(), neg_avg.item()


# CcVAE损失函数（核心：KL散度项乘以beta）
def loss_function(xL1, xR1, xL2, xR2, x_recon_L, x_recon_R, mu, logvar, z_proj, subject_idx,
                  beta=15, contrast_weight=0.5, temperature=0.5):
    # 重建损失（Huber损失，平衡MSE和MAE）
    def huber_loss(input, target, delta=0.1):
        diff = torch.abs(input - target)
        return torch.where(diff < delta, 0.5*diff**2, delta*(diff - 0.5*delta)).mean()
    # 同时重建两次扫描的左右脑
    recon_loss = (huber_loss(x_recon_L, xL1) + huber_loss(x_recon_R, xR1) +
                  huber_loss(x_recon_L, xL2) + huber_loss(x_recon_R, xR2)) / 4
    # KL散度
    kld_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    # 对比损失
    cont_loss, pos_avg, neg_avg = contrastive_loss(z_proj, subject_idx, temperature)
    # 总损失：重建损失 + beta*KL损失 + 对比损失
    total = recon_loss + beta * kld_loss + contrast_weight * cont_loss
    return total, recon_loss, kld_loss, cont_loss, pos_avg, neg_avg


# 训练函数
def train(epoch, model, train_loader, optimizer, current_beta):
    model.train()
    total_loss = 0.0
    recon_total = 0.0
    kld_total = 0.0
    cont_total = 0.0
    pos_avg_total = 0.0
    neg_avg_total = 0.0
    train_pbar = tqdm(train_loader, desc=f'Train Epoch {epoch}')
    for batch_idx, batch_data in enumerate(train_pbar):
        xL1, xR1, xL2, xR2, subject_idx = batch_data
        xL1, xR1, xL2, xR2 = xL1.to(device), xR1.to(device), xL2.to(device), xR2.to(device)
        subject_idx = subject_idx.to(device).long()
        optimizer.zero_grad()
        # 前向传播（CcVAE输出）
        x_recon_L, x_recon_R, mu, logvar, z_proj = model(xL1, xR1, xL2, xR2)
        # 计算损失（传入当前beta）
        loss, recon, kld, cont, pos_avg, neg_avg = loss_function(
            xL1, xR1, xL2, xR2, x_recon_L, x_recon_R, mu, logvar, z_proj, subject_idx,
            beta=current_beta, contrast_weight=args.contrast_weight, temperature=args.temperature
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        # 累计损失
        total_loss += loss.item()
        recon_total += recon.item()
        kld_total += kld.item()
        cont_total += cont.item()
        pos_avg_total += pos_avg
        neg_avg_total += neg_avg
        train_pbar.set_postfix({
            'Loss': f'{loss.item():.6f}',
            'Recon': f'{recon.item():.6f}',
            'KLD': f'{kld.item():.6f}',
            'Contrast': f'{cont.item():.6f}'
        })
    # 计算平均损失并记录
    avg_loss = total_loss / len(train_loader)
    avg_recon = recon_total / len(train_loader)
    avg_kld = kld_total / len(train_loader)
    avg_cont = cont_total / len(train_loader)
    avg_pos = pos_avg_total / len(train_loader)
    avg_neg = neg_avg_total / len(train_loader)
    print(f'====> Epoch {epoch} Train Loss: {avg_loss:.6f} (Recon: {avg_recon:.6f}, KLD: {avg_kld:.6f}, Contrast: {avg_cont:.6f})')
    writer.add_scalar('Train/Total_Loss', avg_loss, epoch)
    writer.add_scalar('Train/Recon_Loss', avg_recon, epoch)
    writer.add_scalar('Train/KLD_Loss', avg_kld, epoch)
    writer.add_scalar('Train/Contrast_Loss', avg_cont, epoch)
    writer.add_scalar('Train/Pos_Avg_Sim', avg_pos, epoch)
    writer.add_scalar('Train/Neg_Avg_Sim', avg_neg, epoch)
    writer.add_scalar('Train/Learning_Rate', optimizer.param_groups[0]['lr'], epoch)


# 测试函数
def test(epoch, model, val_loader, current_beta):
    model.eval()
    total_loss = 0.0
    recon_total = 0.0
    kld_total = 0.0
    cont_total = 0.0
    pos_avg_total = 0.0
    neg_avg_total = 0.0
    with torch.no_grad():
        test_pbar = tqdm(val_loader, desc=f'Test Epoch {epoch}')
        for batch_idx, batch_data in enumerate(test_pbar):
            xL1, xR1, xL2, xR2, subject_idx = batch_data
            xL1, xR1, xL2, xR2 = xL1.to(device), xR1.to(device), xL2.to(device), xR2.to(device)
            subject_idx = subject_idx.to(device).long()
            x_recon_L, x_recon_R, mu, logvar, z_proj = model(xL1, xR1, xL2, xR2)
            loss, recon, kld, cont, pos_avg, neg_avg = loss_function(
                xL1, xR1, xL2, xR2, x_recon_L, x_recon_R, mu, logvar, z_proj, subject_idx,
                beta=current_beta, contrast_weight=args.contrast_weight, temperature=args.temperature
            )
            total_loss += loss.item()
            recon_total += recon.item()
            kld_total += kld.item()
            cont_total += cont.item()
            pos_avg_total += pos_avg
            neg_avg_total += neg_avg
            test_pbar.set_postfix({
                'Loss': f'{loss.item():.6f}',
                'Recon': f'{recon.item():.6f}',
                'KLD': f'{kld.item():.6f}',
                'Contrast': f'{cont.item():.6f}'
            })
    avg_loss = total_loss / len(val_loader)
    avg_recon = recon_total / len(val_loader)
    avg_kld = kld_total / len(val_loader)
    avg_cont = cont_total / len(val_loader)
    avg_pos = pos_avg_total / len(val_loader)
    avg_neg = neg_avg_total / len(val_loader)
    print(f'====> Epoch {epoch} Test Loss: {avg_loss:.6f} (Recon: {avg_recon:.6f}, KLD: {avg_kld:.6f}, Contrast: {avg_cont:.6f})')
    writer.add_scalar('Test/Total_Loss', avg_loss, epoch)
    writer.add_scalar('Test/Recon_Loss', avg_recon, epoch)
    writer.add_scalar('Test/KLD_Loss', avg_kld, epoch)
    writer.add_scalar('Test/Contrast_Loss', avg_cont, epoch)
    writer.add_scalar('Test/Pos_Avg_Sim', avg_pos, epoch)
    writer.add_scalar('Test/Neg_Avg_Sim', avg_neg, epoch)
    return avg_loss


# 潜在空间可视化
def visualize_latent_space(epoch, model, val_loader, num_repeats=5):
    all_latents = []
    all_subjects = []
    for _ in range(num_repeats):
        with torch.no_grad():
            for batch_data in val_loader:
                xL1, xR1, xL2, xR2, subject_idx = batch_data
                xL1, xR1, xL2, xR2 = xL1.to(device), xR1.to(device), xL2.to(device), xR2.to(device)
                if isinstance(model, nn.DataParallel):
                    mu, _ = model.module.get_latent_variables(xL1, xR1, xL2, xR2)
                else:
                    mu, _ = model.get_latent_variables(xL1, xR1, xL2, xR2)
                all_latents.append(mu.cpu().numpy())
                all_subjects.append(subject_idx.numpy())
    all_latents = np.vstack(all_latents)
    all_subjects = np.hstack(all_subjects)
    # TSNE降维
    tsne = TSNE(n_components=2, random_state=42)
    latent_2d = tsne.fit_transform(all_latents)
    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(latent_2d[:, 0], latent_2d[:, 1], c=all_subjects, cmap='tab20', s=30)
    plt.colorbar(scatter, label='Subject Index')
    plt.title(f'Latent Space - Epoch {epoch}')
    plt.savefig(f"{args.Output_path}/figures/latent_space_{epoch}.png")
    plt.close()
    # 计算同被试/异被试距离
    same_distances, diff_distances = [], []
    for i in range(len(all_subjects)):
        for j in range(i+1, len(all_subjects)):
            dist = np.linalg.norm(all_latents[i] - all_latents[j])
            if all_subjects[i] == all_subjects[j]:
                same_distances.append(dist)
            else:
                diff_distances.append(dist)
    if same_distances and diff_distances:
        avg_same = np.mean(same_distances)
        avg_diff = np.mean(diff_distances)
        ratio = avg_same / avg_diff
        print(f"Epoch {epoch}: Same-subject Distance={avg_same:.4f}, Different-subject Distance={avg_diff:.4f}, Ratio={ratio:.4f}")
        writer.add_scalar('Metrics/Same_Subject_Distance', avg_same, epoch)
        writer.add_scalar('Metrics/Diff_Subject_Distance', avg_diff, epoch)


# 早停机制
class EarlyStopping:
    def __init__(self, patience=20, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
        self.early_stop = False
    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

# 主训练流程
def main():
    print("Loading datasets...")
    train_base = PairedBrainDataset(
        f"{args.data_path}/train_rest1.h5",
        f"{args.data_path}/train_rest2.h5",
        time_points_per_subject=175,
        add_noise=True
    )
    val_base = PairedBrainDataset(
        f"{args.data_path}/val_rest1.h5",
        f"{args.data_path}/val_rest2.h5",
        time_points_per_subject=175,
        add_noise=False
    )
    train_dataset = ContrastiveDatasetWrapper(train_base)
    val_dataset = ContrastiveDatasetWrapper(val_base)
    train_sampler = ContrastiveSampler(
        train_base,
        subjects_per_batch=args.subjects_per_batch,
        samples_per_subject=args.samples_per_subject
    )
    val_sampler = ContrastiveSampler(
        val_base,
        subjects_per_batch=args.subjects_per_batch,
        samples_per_subject=args.samples_per_subject
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=4,
        pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        num_workers=4,
        pin_memory=True
    )
    # 初始化模型（传入beta参数）
    model = BetaCVAE(
        z_dim=args.zdim,
        nc=1,
        cirpad_dire=(False, True),
        use_contrastive=True,
        beta=args.vae_beta  # 关键：将命令行传入的beta参数传入模型
    ).to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    early_stopping = EarlyStopping(patience=args.patience, min_delta=args.min_delta)
    best_val_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        # 动态调整beta（前期小beta侧重重建，后期大beta增强KL约束）
        current_beta = 5.0 + (epoch / 50) * 15 if epoch < 50 else args.vae_beta
        train(epoch, model, train_loader, optimizer, current_beta)
        val_loss = test(epoch, model, val_loader, current_beta)
        scheduler.step(val_loss)
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'beta': current_beta  # 记录当前beta值
            }, "best_model.pth")
            print(f"Saved best model at epoch {epoch}")
        # 每10个epoch可视化潜在空间
        if epoch % 10 == 0:
            visualize_latent_space(epoch, model, val_loader)
        # 早停检查
        if args.early_stopping and early_stopping(val_loss):
            print(f"Early stopping at epoch {epoch}")
            break
    # 保存最终模型
    save_checkpoint({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': best_val_loss,
        'beta': args.vae_beta
    }, "final_model.pth")
    writer.close()
    print("Training completed!")


if __name__ == "__main__":
    main()