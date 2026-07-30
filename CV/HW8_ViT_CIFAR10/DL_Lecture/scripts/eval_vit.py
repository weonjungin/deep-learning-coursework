import torch
import yaml
import sys
import os

import torchvision
import torchvision.transforms as transforms

from tqdm import tqdm

from torch.utils.data import TensorDataset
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

    # YAML 파일에서 파라미터 로드
    with open(params_filename, 'r', encoding="UTF8") as f:
        params = yaml.safe_load(f)

    # 모델 이름과 이미지 처리기 초기화
    model_name = params['model']
    image_processor = ViTImageProcessor.from_pretrained(model_name)
    
    # GPU 사용이 가능하면 사용하고, 불가능하면 CPU 활용
    print("GPU Available:", torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    timestamp = "1749106580"
    out_dir = os.path.abspath((os.path.join(os.path.curdir, "runs", timestamp)))

    # 데이터 로드
    if params['task'] == "ImageNet":
        pass
    elif params['task'] == "CIFAR10":
        transforms_val = transforms.Compose([
            transforms.Lambda(lambda x: image_processor(images=x, return_tensors="pt", do_rescale=True, do_normalize=True))
            # validation data를 위한 transforms
        ])

        test_dataset = torchvision.datasets.CIFAR10(root="./data/", train=False, transform=transforms_val, download=True)


    # data 개수 확인
    print('The number of test data: ', len(test_dataset))

    # 테스트 데이터 로더 설정
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=params['batch_size'], shuffle=False)

    # 학습 모델 생성
    model = ViT_model(model_name).to(device)  # 모델을 지정한 device로 올려줌, dropout x

    # test 시작
    model.eval()

    # 저장된 state 불러오기
    checkpoint_dir = os.path.abspath(os.path.join(out_dir, "checkpoints/best.pth"))

    # TODO : 세팅값 마다 save_path를 바꾸어 로드
    checkpoint = torch.load(checkpoint_dir)
    model.load_state_dict(checkpoint['model_state_dict'])
    correct_cnt = 0

    iter = 0
    # 테스트 데이터셋에 대해 예측 수행
    for x, y in tqdm(test_loader):
        x = x.to(device)
        y = y.to(device)
        x['pixel_values'] = x['pixel_values'].squeeze()  # 모델 입력에 맞게 데이터 크기 조정
        pred = model.forward(x)
        _, top_pred = torch.topk(pred, k=1, dim=-1)  # 가장 높은 확률을 가진 클래스 선택
        top_pred = top_pred.squeeze(dim=1) # 차원 축소
        correct_cnt += int(torch.sum(top_pred == y)) # 예측값과 실제값 비교하여 맞춘 개수 카운트

        # 첫 번째 배치에 대해 예측값과 실제값 저장
        if iter == 0:
            total_pred = top_pred
            total_y = y
        total_pred = torch.cat((total_pred, top_pred))
        total_y = torch.cat((total_y, y))
        iter += 1

    # 정확도 계산
    accuracy = correct_cnt / len(test_dataset) * 100
    print("test accuracy: %.2f%%" % accuracy)

if __name__ == "__main__":
    main()