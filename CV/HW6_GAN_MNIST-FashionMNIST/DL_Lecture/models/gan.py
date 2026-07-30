import torch
import torch.nn as nn

# Generator: 입력 노이즈 벡터를 28x28 이미지로 변환
class vanilla_G(nn.Module):
    def __init__(self, z_dim, img_size):
        super().__init__()
        self.img_size = img_size

        # 노이즈 벡터(z_dim)를 입력받아 점점 확장하여 28x28 이미지 생성
        self.G = nn.Sequential(
            nn.Linear(in_features=z_dim, out_features=256),
            nn.ReLU(),
            nn.Linear(in_features=256, out_features=512),
            nn.ReLU(),
            nn.Linear(in_features=512, out_features=1024),
            nn.ReLU(),
            nn.Linear(in_features=1024, out_features=self.img_size * self.img_size),    # 28x28 = 784
            nn.Tanh()   # 출력 픽셀 값을 [-1, 1] 범위로 정규화
        )
    def forward(self, x): # [batch, z_dim]
        batch_size = x.shape[0]
        out = self.G(x)     # 노이즈를 이미지로 생성
        out = out.view(batch_size, 1, self.img_size, self.img_size)     # [batch, 1, 28, 28] 형태로 reshape
        return out

# Discriminator: 이미지가 진짜인지 판별하는 네트워크
class vanilla_D(nn.Module):
    def __init__(self, img_size):
        super().__init__()
        self.img_size = img_size

        # real는 1, fake는 0으로 분류해야함
        # 이미지를 1D 벡터로 flatten하여 단계적으로 줄이며 확률값 출력
        self.D = nn.Sequential(
            nn.Linear(in_features=self.img_size * self.img_size, out_features=1024),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=1024, out_features=512),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=512, out_features=256),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=256, out_features=128),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=128, out_features=1),
            nn.Sigmoid(),   # 0~1 사이의 확률값 출력
        )

    def forward(self, x): # [batch, 1, img_size, img_size]
        batch_size = x.shape[0]
        out = x.view(batch_size, -1)    # 이미지를 1D 벡터로 flatten
        out = self.D(out) # [batch, 1]  # 진짜/가짜 판별 확률값
        return out


# Generator Loss: G가 생성한 이미지를 D가 진짜로 오판하게 유도
class G_Loss(nn.Module):
    def __init__(self, device):
        super(G_Loss, self).__init__()
        self.device = device
        self.criterion = nn.BCELoss()   # Binary Cross Entropy
                                        # 이진 분류에서 확률 출력값과 실제 정답 간의 차이를 측정

    def forward(self, fake):
        # Generator는 Discriminator가 fake 이미지를 진짜로 착각하도록 -> label=1로 설정
        ones = torch.ones_like(fake).to(self.device)  # Discriminator가 생성된 이미지를 실제 이미지로 판별하도록 1로 채워진 레이블 생성
        g_loss = self.criterion(fake, ones)  # 생성된 이미지가 실제 이미지로 판별되도록 BCELoss 계산
        return g_loss


# Discriminator Loss: D가 real은 1로, fake는 0으로 분류하도록 학습
# 진짜/가짜 이미지에 대한 이진 분류 성능을 측정하기 위해
class D_Loss(nn.Module):
    def __init__(self, device):
        super(D_Loss, self).__init__()
        self.device = device
        self.criterion = nn.BCELoss()

    def forward(self, D_real, D_fake):
        # real 이미지 → 1, fake 이미지 → 0으로
        ones = torch.ones_like(D_real).to(self.device)  # 실제 이미지의 정답은 1
        zeros = torch.zeros_like(D_fake).to(self.device)  # 생성 이미지의 정답은 0

        d_real_loss = self.criterion(D_real, ones)  # 실제 이미지를 진짜로 분류하도록 학습
        d_fake_loss = self.criterion(D_fake, zeros) # 생성 이미지를 가짜로 분류하도록 학습
        d_loss = d_real_loss + d_fake_loss  # 전체 Discriminator Loss 계산

        return d_loss, d_real_loss, d_fake_loss
