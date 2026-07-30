import time
import sys
import yaml
import random
import os
import torch
from ultralytics import YOLO


def main():
    print("YOLOv5 Training with TensorBoard Logging")

    if len(sys.argv) >= 2:
        params_filename = sys.argv[1]
        print(sys.argv)
    else:
        params_filename = '../config/mask_faster_rcnn.yaml'

    with open(params_filename, 'r', encoding="UTF8") as f:
        params = yaml.safe_load(f)

    # 랜덤 시드 세팅
    if 'random_seed' in params:
        seed = params['random_seed']
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print("Device:", device)
    torch.backends.cudnn.benchmark = True

    # 데이터 경로 출력
    if params['task'] == "Mask":
        print('train 데이터 images 수 : {}'.format(len(os.listdir(params['data_files']['image_file']))))
        print('val 데이터 images 수 : {}'.format(len(os.listdir(params['data_files']['image_val_file']))))

    # 모델 로드
    model = YOLO('yolov5s.pt')  # pretrained 작은 YOLOv5 모델 사용

    # 출력 디렉토리 설정
    timestamp = str(int(time.time()))
    print(f" 현재 타임스탬프: {timestamp}")
    out_dir = os.path.abspath(os.path.join(os.path.curdir, "runs", timestamp))
    checkpoint_dir = os.path.abspath(os.path.join(out_dir, "checkpoints"))

    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    # training 시작
    print('========================================')
    print("Start training...")

    model.train(
        data=params['data_files']['data_yaml'],  # 여기에 data.yaml 경로를 지정해야 함
        epochs=params['max_epochs'],
        imgsz=params.get('img_size', 640),  # default 640
        batch=params['batch_size'],
        device=device,
        project=out_dir,
        name='yolov5_mask_train',
        exist_ok=True
    )


if __name__ == '__main__':
    main()
