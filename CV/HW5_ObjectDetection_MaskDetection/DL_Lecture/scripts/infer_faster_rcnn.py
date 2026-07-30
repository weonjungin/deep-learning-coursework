import torch
import yaml
import sys
import os
from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

def plot_yolo_prediction(img_path, results):
    img = Image.open(img_path).convert("RGB")
    fig, ax = plt.subplots(1)
    ax.imshow(img)

    boxes = results.boxes.xyxy.cpu().numpy()
    labels = results.boxes.cls.cpu().numpy()
    scores = results.boxes.conf.cpu().numpy()

    for box, label, score in zip(boxes, labels, scores):
        xmin, ymin, xmax, ymax = box
        rect = patches.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, linewidth=2, edgecolor='r', facecolor='none')
        ax.add_patch(rect)
        ax.text(xmin, ymin, f"{int(label)}:{score:.2f}", color='white', fontsize=8, backgroundcolor='red')

    plt.axis('off')
    plt.show()

def main():
    print('YOLOv5 Inference')

    if len(sys.argv) >= 2:
        params_filename = sys.argv[1]
        print(sys.argv)
    else:
        params_filename = '../config/mask_faster_rcnn.yaml'

    with open(params_filename, 'r', encoding="UTF8") as f:
        params = yaml.safe_load(f)

    print("GPU Available:", torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    timestamp = "1746012263"
    out_dir = os.path.abspath((os.path.join(os.path.curdir, "runs", timestamp)))

    checkpoint_path = os.path.join(out_dir, "yolov5_mask_train", "weights", "best.pt")
    model = YOLO(checkpoint_path)

    test_images_dir = params['data_files']['image_test_file']
    test_images = [os.path.join(test_images_dir, img) for img in os.listdir(test_images_dir) if img.endswith(('jpg', 'png', 'jpeg'))]

    for img_path in test_images[:5]:  # 예시로 5장만 추론
        results = model.predict(img_path, device=device, imgsz=params.get('img_size', 640), conf=0.5)[0]

        print(f"Image: {os.path.basename(img_path)}")
        print("Predicted Labels:", results.boxes.cls.cpu().numpy())
        print("Predicted Boxes:", results.boxes.xyxy.cpu().numpy())
        plot_yolo_prediction(img_path, results)

if __name__ == "__main__":
    main()