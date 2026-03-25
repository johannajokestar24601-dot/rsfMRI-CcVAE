import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import numpy as np
from torch.utils.data import Dataset, DataLoader
import h5py
from torchvision import transforms
from PIL import Image

class CcVAE(nn.Module):

    def __init__(self, z_dim=256, nc=1, cirpad_dire=(False, True), use_contrastive=True, beta=1.0):  # 新增beta参数
        super(BetaCVAE, self).__init__()
        self.z_dim = z_dim
        self.nc = nc
        self.cirpad_dire = cirpad_dire
        self.use_contrastive = use_contrastive
        self.beta = beta  # 存储beta参数，用于KL散度加权
        
        self.ocs = [64, 128, 128, 256, 256]
        self.nLays = len(self.ocs)
        self.topW = int(192 / 2 ** self.nLays)

        # 编码器：处理第一次扫描的左右脑 (4D/5D输入)
        self.ConvL1 = nn.Conv2d(1, int(self.ocs[0] / 2), 8, 2, 0)
        self.ConvR1 = nn.Conv2d(1, int(self.ocs[0] / 2), 8, 2, 0)
        self.EncConvs1 = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.ocs[i-1], self.ocs[i], 4, 2, 0),
                nn.GroupNorm(num_groups=8, num_channels=self.ocs[i]),
                nn.Dropout(0.2)
            )
            for i in range(1, self.nLays)
        ])

        # 编码器：处理第二次扫描的左右脑
        self.ConvL2 = nn.Conv2d(1, int(self.ocs[0] / 2), 8, 2, 0)
        self.ConvR2 = nn.Conv2d(1, int(self.ocs[0] / 2), 8, 2, 0)
        self.EncConvs2 = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.ocs[i-1], self.ocs[i], 4, 2, 0),
                nn.GroupNorm(num_groups=8, num_channels=self.ocs[i]),
                nn.Dropout(0.2)
            )
            for i in range(1, self.nLays)
        ])

        # 合并两次扫描的特征并映射到潜在空间
        self.fc1 = nn.Linear(self.ocs[-1] * self.topW ** 2 * 2, z_dim * 2)

        # 解码器：结合潜在变量和条件特征
        self.fc2 = nn.Linear(z_dim + self.ocs[-1] * self.topW ** 2, self.ocs[-1] * self.topW ** 2)
        self.DecConvs = nn.ModuleList([
            nn.Sequential(
                nn.ConvTranspose2d(self.ocs[i], self.ocs[i-1], 4, 2, 3),
                nn.GroupNorm(num_groups=8, num_channels=self.ocs[i-1]),
                nn.Dropout(0.2)
            )
            for i in range(4, 0, -1)
        ])
        self.tConvL = nn.ConvTranspose2d(int(self.ocs[0] / 2), nc, 8, 2, 9)
        self.tConvR = nn.ConvTranspose2d(int(self.ocs[0] / 2), nc, 8, 2, 9)

        # 对比学习投影头
        if use_contrastive:
            self.projection = nn.Sequential(
                nn.Linear(z_dim, z_dim),
                nn.BatchNorm1d(z_dim),
                nn.ReLU(inplace=True),
                nn.Linear(z_dim, z_dim)
            )

        self.relu = nn.ReLU(inplace=True)
        self.weight_init()

    def cirpad(self, x, padding, cirpad_dire):
        """处理4D和5D张量的循环填充"""
        if x.dim() == 4:  # 4D: [B, C, H, W]
            # 水平填充
            if cirpad_dire[0]:
                x = F.pad(x, (padding, padding, 0, 0), 'circular')
            else:
                x = F.pad(x, (padding, padding, 0, 0), "constant", 0)
            # 垂直填充
            if cirpad_dire[1]:
                x = F.pad(x, (0, 0, padding, padding), 'circular')
            else:
                x = F.pad(x, (0, 0, padding, padding), "constant", 0)
                
        elif x.dim() == 5:  # 5D: [B, T, C, H, W]
            if x.size(1) == 1:
                x = x.squeeze(1)  # 转为 [B, C, H, W]
                # 水平填充
                if cirpad_dire[0]:
                    x = F.pad(x, (padding, padding, 0, 0), 'circular')
                else:
                    x = F.pad(x, (padding, padding, 0, 0), "constant", 0)
                # 垂直填充
                if cirpad_dire[1]:
                    x = F.pad(x, (0, 0, padding, padding), 'circular')
                else:
                    x = F.pad(x, (0, 0, padding, padding), "constant", 0)
            else:
                raise ValueError(f"5D input with time points > 1 not supported, got {x.size(1)} time points")
        else:
            raise ValueError(f"Unsupported tensor dimension: {x.dim()}, expected 4D or 5D with time=1")
        return x

    def weight_init(self):
        for block in self._modules:
            if isinstance(self._modules[block], nn.ModuleList):
                for m in self._modules[block]:
                    if isinstance(m, nn.Sequential):
                        for layer in m:
                            layer.apply(kaiming_init)
                    else:
                        m.apply(kaiming_init)
            else:
                self._modules[block].apply(kaiming_init)

    def _encode_scan(self, xL, xR, convL, convR, enc_convs):
        xL = self.cirpad(xL, 3, self.cirpad_dire)
        xR = self.cirpad(xR, 3, self.cirpad_dire)
        x = torch.cat((convL(xL), convR(xR)), 1)
        x = self.relu(x)
        for lay in range(self.nLays - 1):
            x = self.cirpad(x, 1, self.cirpad_dire)
            x = self.relu(enc_convs[lay](x))
        x = x.view(-1, self.ocs[-1] * self.topW * self.topW)
        return x

    def _encode(self, xL1, xR1, xL2, xR2):
        enc1 = self._encode_scan(xL1, xR1, self.ConvL1, self.ConvR1, self.EncConvs1)
        enc2 = self._encode_scan(xL2, xR2, self.ConvL2, self.ConvR2, self.EncConvs2)
        combined = torch.cat([enc1, enc2], dim=1)
        z_dist = self.fc1(combined)
        return z_dist

    def _decode(self, z, xL1, xR1, xL2, xR2):
        cond = self._encode_scan(xL1, xR1, self.ConvL1, self.ConvR1, self.EncConvs1)
        z_cond = torch.cat([z, cond], dim=1)
        x = self.relu(self.fc2(z_cond).view(-1, self.ocs[-1], self.topW, self.topW))
        for lay in range(self.nLays - 1):
            x = self.cirpad(x, 1, self.cirpad_dire)
            x = self.relu(self.DecConvs[lay](x))
        xL, xR = torch.chunk(x, 2, dim=1)
        xrL = self.tConvL(self.cirpad(xL, 3, self.cirpad_dire))
        xrR = self.tConvR(self.cirpad(xR, 3, self.cirpad_dire))
        return xrL, xrR

    def reparametrize(self, mu, logvar):
        std = logvar.div(2).exp()
        eps = torch.randn_like(std)
        return mu + std * eps

    def forward(self, xL1, xR1, xL2, xR2):
        distributions = self._encode(xL1, xR1, xL2, xR2)
        mu = distributions[:, :self.z_dim]
        logvar = distributions[:, self.z_dim:]
        z = self.reparametrize(mu, logvar)
        x_recon_L, x_recon_R = self._decode(z, xL1, xR1, xL2, xR2)
        if self.use_contrastive:
            z_proj = self.projection(mu)
            return x_recon_L, x_recon_R, mu, logvar, z_proj
        else:
            return x_recon_L, x_recon_R, mu, logvar

    def get_latent_variables(self, xL1, xR1, xL2, xR2):
        distributions = self._encode(xL1, xR1, xL2, xR2)
        mu = distributions[:, :self.z_dim]
        logvar = distributions[:, self.z_dim:]
        return mu, logvar


# 数据集类保持不变
class PairedBrainDataset(Dataset):
    def __init__(self, data_path1, data_path2, time_points_per_subject=175, add_noise=True):
        self.time_points_per_subject = time_points_per_subject
        self.add_noise = add_noise
        self.transform = transforms.Compose([
            transforms.Lambda(lambda x: x.numpy().squeeze()),
            transforms.Lambda(lambda x: (x - x.min()) / (x.max() - x.min())),
            transforms.Lambda(lambda x: torch.tensor(x, dtype=torch.float32)),
            transforms.Lambda(lambda x: x.unsqueeze(0))
        ])
        
        with h5py.File(data_path1, 'r') as f1, h5py.File(data_path2, 'r') as f2:
            self.left1 = torch.from_numpy(f1['LeftData'][:]).float()
            self.right1 = torch.from_numpy(f1['RightData'][:]).float()
            self.left2 = torch.from_numpy(f2['LeftData'][:]).float()
            self.right2 = torch.from_numpy(f2['RightData'][:]).float()
        
        self.num_subjects = self.left1.shape[0] // time_points_per_subject
        self.left1 = self.left1.reshape(self.num_subjects, time_points_per_subject, 1, 192, 192)
        self.right1 = self.right1.reshape(self.num_subjects, time_points_per_subject, 1, 192, 192)
        self.left2 = self.left2.reshape(self.num_subjects, time_points_per_subject, 1, 192, 192)
        self.right2 = self.right2.reshape(self.num_subjects, time_points_per_subject, 1, 192, 192)

    def __getitem__(self, idx):
        subject_data1 = (self.left1[idx], self.right1[idx])
        subject_data2 = (self.left2[idx], self.right2[idx])
        t1 = np.random.randint(0, self.time_points_per_subject)
        t2 = np.random.randint(0, self.time_points_per_subject)
        xL1, xR1 = subject_data1[0][t1], subject_data1[1][t1]
        xL2, xR2 = subject_data2[0][t2], subject_data2[1][t2]
        xL1 = self.transform(xL1)
        xR1 = self.transform(xR1)
        xL2 = self.transform(xL2)
        xR2 = self.transform(xR2)
        return xL1, xR1, xL2, xR2, idx

    def __len__(self):
        return self.num_subjects


# 初始化函数保持不变
def kaiming_init(m):
    if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
        init.kaiming_normal_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0)
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm)):
        m.weight.data.fill_(1)
        if m.bias is not None:
            m.bias.data.fill_(0)

def normal_init(m, mean, std):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        m.weight.data.normal_(mean, std)
        if m.bias.data is not None:
            m.bias.data.zero_()
    elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d, nn.GroupNorm)):
        m.weight.data.fill_(1)
        if m.bias is not None:
            m.bias.data.zero_()