import torch
import yaml
import sys
import os
from ultralytics import YOLO

def main():
    print('YOLOv5 Model Evaluation')

    if len(sys.argv) >= 2:
        params_filename = sys.argv[1]
        print(sys.argv)
    else:
        params_filename = '../config/mask_faster_rcnn.yaml'

    with open(params_filename, 'r', encoding="UTF8") as f:
        params = yaml.safe_load(f)

    # GPU 사용이 가능하면 사용하고, 불가능하면 CPU 활용
    print("GPU Available:", torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    timestamp = "1746016518"
    out_dir = os.path.abspath((os.path.join(os.path.curdir, "runs", timestamp)))

    # 저장된 YOLO 모델 로드
    checkpoint_path = 'C:/Users/Catholic/PycharmProjects/PythonProject/DL_Lecture/scripts/runs/1745925687/yolov5_mask_train/weights/best.pt'
    model = YOLO(checkpoint_path)

    # validation 시작
    results = model.val(
        data=params['data_files']['data_yaml'],  # data.yaml 경로
        batch=params['batch_size'],
        imgsz=params.get('img_size', 640),
        device=device
    )

    print(f"Validation mAP50: {results.box.map50:.4f}")
    print(f"Validation mAP50-95: {results.box.map:.4f}")

if __name__ == "__main__":
    main()
