import torch
import yaml
import sys
import os

import torchvision
import torchvision.transforms as transforms

from torch.utils.data import TensorDataset
from torchvision.datasets import ImageFolder
from matplotlib import pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from DL_Lecture.models.vit import ViT_model
from transformers import ViTImageProcessor

def main():
    print('ViT for CIFAR10 evaluation')

    if len(sys.argv) >= 2:
        params_filename = sys.argv[1]
        print(sys.argv)
    else:
        params_filename = '../config/cifar10_vit.yaml'

    # YAML 파일에서 설정 값 로드
    with open(params_filename, 'r', encoding="UTF8") as f:
        params = yaml.safe_load(f)

    # 모델 이름 로드 및 이미지 처리기 설정
    model_name = params['model']
    image_processor = ViTImageProcessor.from_pretrained(model_name)
    
    # GPU 사용이 가능하면 사용하고, 불가능하면 CPU 활용
    print("GPU Available:", torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    timestamp = "1749100724"
    out_dir = os.path.abspath((os.path.join(os.path.curdir, "runs", timestamp)))

    # 데이터 로드
    if params['task'] == "ImageNet":
        pass
    elif params['task'] == "CIFAR10":
        transforms_test = transforms.Compose([
            transforms.Lambda(lambda x: image_processor(images=x, return_tensors="pt", do_rescale=True, do_normalize=True))
        ])

    # 예시 이미지를 로드하여 전처리 적용
    imgs = ImageFolder('C:/Users/Catholic/PycharmProjects/PythonProject/DL_Lecture/scripts/example', transform=transforms_test)
    print("imgs:", imgs)
    inference_loader = torch.utils.data.DataLoader(imgs, batch_size=1) # 데이터 로더 설정 (배치 사이즈 1로 설정)

    print("test_loader:", inference_loader)
    print(inference_loader.dataset)

    # 학습 모델 생성
    model = ViT_model(model_name).to(device)  # 모델을 지정한 device로 올려줌, dropout x

    # test 시작
    model.eval()

    # 저장된 state 불러오기
    checkpoint_dir = os.path.abspath(os.path.join(out_dir, "checkpoints/best.pth"))

    # TODO : 세팅값 마다 save_path를 바꾸어 로드
    checkpoint = torch.load(checkpoint_dir)
    model.load_state_dict(checkpoint['model_state_dict'])

    # CIFAR-10 클래스 레이블
    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

    # 예시 이미지에 대해 예측 수행
    for thisimg, label in inference_loader:
        plt.imshow(thisimg['pixel_values'].squeeze().permute(1, 2, 0))
        plt.show()

        thisimg = thisimg.to(device)
        thisimg['pixel_values'] = thisimg['pixel_values'].squeeze().unsqueeze(0)

        # 모델을 통한 예측
        pred = model.forward(thisimg)  # 모델을 통해 예측 결과 얻기
        _, top_pred = torch.topk(pred, k=1, dim=-1) # 예측값 중 가장 확률이 높은 클래스 선택
        top_pred = top_pred.squeeze(dim=1) # 차원 축소
        print("--------------------------------------")
        print("truth:", classes[label]) # 실제 레이블 출력
        print("model prediction:", classes[top_pred]) # 모델 예측 결과 출력

if __name__ == "__main__":
    main()