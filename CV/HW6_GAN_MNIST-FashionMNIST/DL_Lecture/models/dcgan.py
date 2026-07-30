import torch.nn as nn

# Networks G & D
# DCGAN Generator: ConvTranspose2d로 이미지 생성
class dcgan_G(nn.Module):
    def __init__(self, z_dim, img_size):
        super().__init__()
        self.img_size = img_size

        # Transposed Convolution을 사용해 점점 이미지 해상도를 키워가는 구조 / 공간 정보를 보존하며 이미지 크기를 확장하기 위함
        self.G = nn.Sequential(
            # [batch, z_dim, 1, 1] -> [batch, 64, 7, 7]
            nn.ConvTranspose2d(in_channels=z_dim, out_channels=64, kernel_size=7,
                               stride=1, padding=0, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            # [64, 7, 7] -> [32, 14, 14]
            nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=4,
                               stride=2, padding=1, bias=False), # [32, 14, 14]
            nn.BatchNorm2d(32),
            nn.ReLU(),

            # [32, 14, 14] -> [1, 28, 28]
            nn.ConvTranspose2d(in_channels=32, out_channels=1, kernel_size=4,
                               stride=2, padding=1, bias=False),
            nn.Tanh()   # [-1, 1] 범위로 정규화
        )

        # 가중치 초기화
        for m in self.modules() :
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight.data, mean=0.0, std=0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight.data, 1.0, 0.02)
                nn.init.constant_(m.bias.data, 0)

    def forward(self, x):
        batch_size = x.shape[0]
        x = x.view(batch_size, -1, 1, 1)    # 노이즈를 Conv 입력 형태로 reshape
        out = self.G(x)                     # ConvTranspose2d 연산을 통해 이미지 생성
        return out                           # 출력 : batch, 1, 28, 28]

# DCGAN Discriminator: Conv2d로 특징 추출 후 판별
class dcgan_D(nn.Module):
    def __init__(self, img_size):
        super().__init__()
        self.img_size = img_size

        # Convolution을 통해 점점 특징을 추출하고, 마지막에는 1개의 확률값 출력
        self.D = nn.Sequential(
            # [batch, 1, 28, 28] -> [32, 14, 14]
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=4,
                      stride=2, padding=1, bias=False), # [32, 14, 14]
            nn.BatchNorm2d(num_features=32),
            nn.LeakyReLU(negative_slope=0.2),

            # [32, 14, 14] → [64, 7, 7]
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4,
                      stride=2, padding=1, bias=False), # [64, 7, 7]
            nn.BatchNorm2d(num_features=64),
            nn.LeakyReLU(negative_slope=0.2),

            # [64, 7, 7] → [1, 1, 1] -> 확률값 출력
            nn.Conv2d(in_channels=64, out_channels=1, kernel_size=7,
                      stride=1, padding=0, bias=False),
            nn.Sigmoid(),   # 출력 확률값 (0~1)
        )

        # 가중치 초기화
        for m in self.modules() :
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight.data, mean=0.0, std=0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight.data, 1.0, 0.02)
                nn.init.constant_(m.bias.data, 0)

    def forward(self, x):
        batch_size = x.shape[0] # 입력 : [b, 1, 28, 28]
        out = self.D(x) # 출력 : [batch, 1, 1, 1]
        out = out.squeeze()     # [batch] 형태로 변환
        return out              # 각 이미지가 Real일 확률