import torch
import torch.nn as nn

# Networks G & D
# z 벡터와 label을 결합하여 이미지를 생성하는 네트워크
class conditional_G(nn.Module):
    def __init__(self, z_dim, img_size):
        super().__init__()
        self.img_size = img_size
        self.G = nn.Sequential(
            nn.Linear(in_features=z_dim * 2, out_features=256),  # input size is z_dim + condition size / 원하는 클래스(label)에 맞는 이미지를 생성하기 위해 조건 정보를 함께 입력
            nn.ReLU(),
            nn.Linear(in_features=256, out_features=512),
            nn.ReLU(),
            nn.Linear(in_features=512, out_features=1024),
            nn.ReLU(),
            nn.Linear(in_features=1024, out_features=self.img_size * self.img_size),    # 최종 출력: 이미지 크기 (28x28 = 784)
            nn.Tanh()   # [-1, 1] 범위로 정규화
        )

    def forward(self, x, c):    # x: 노이즈 벡터, c: label
        batch_size = x.shape[0]
        c = c.unsqueeze(1).expand(x.size())  # 조건 벡터 c를 입력 z와 같은 크기로 확장
        x = torch.cat((x, c), dim=1)  # z와 c를 연결하여 Generator 입력 생성
        out = self.G(x) # Generator에 입력
        out = out.view(batch_size, 1, self.img_size, self.img_size)    # 최종 출력 벡터를 이미지 형상 [B, 1, 28, 28]으로 reshape
        return out

# 이미지와 label을 결합하여 진짜,가짜 여부를 판단하는 네트워크
class conditional_D(nn.Module):
    def __init__(self, img_size):
        super().__init__()
        self.img_size = img_size
        self.D = nn.Sequential(
            nn.Linear(in_features=self.img_size * self.img_size * 2, out_features=1024),    #  입력 : flatten 이미지 + flatten 조건 (784 * 2 차원) / 단순히 이미지뿐 아니라 해당 이미지가 조건과 일치하는지도 판단해야 함
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=1024, out_features=512),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=512, out_features=256),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=256, out_features=128),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=128, out_features=1),
            nn.Sigmoid(),   # 출력 확률값 (0: 가짜, 1: 진짜)
        )

    def forward(self, x, c):
        batch_size = x.shape[0]
        out = x.view(batch_size, -1)               # 이미지 벡터를 1D로 변환
        c = c.unsqueeze(1).expand(out.size())      # 조건 벡터를 이미지 크기와 맞춤
        out = torch.cat((out, c), dim=1)    # 이미지 + 조건 연결
        out = self.D(out)  # [batch, 1]            # Discriminator에 입력 -> 확률 출력
        return out                                 # shape: [batch, 1]