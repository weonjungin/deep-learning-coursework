import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 이미지 경로
image_path = "C:/Users/Catholic/PycharmProjects/PythonProject/DL_Lecture/data/test_image.png"

# 라벨 파일 경로
txt_path = image_path.replace('.png', '.txt').replace('.jpg', '.txt')

# 이미지 로드
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"이미지를 불러올 수 없습니다: {image_path}")

# 이미지 크기
img_height, img_width, _ = img.shape

# 클래스별 라벨 및 색상 정의
CLASS_LABELS = {
    0: ("no_mask", (0, 0, 255)),
    1: ("mask", (0, 255, 0)),
    2: ("incorrect_mask", (255, 0, 0))
}

# 텍스트 파일 읽고 바운딩 박스 그리기
with open(txt_path, 'r') as f:
    lines = f.readlines()

for line in lines:
    class_id, x_center, y_center, width, height = map(float, line.strip().split())
    xmin = int((x_center - width / 2) * img_width)
    ymin = int((y_center - height / 2) * img_height)
    xmax = int((x_center + width / 2) * img_width)
    ymax = int((y_center + height / 2) * img_height)

    label, color = CLASS_LABELS.get(int(class_id), ("unknown", (255, 255, 255)))

    cv2.rectangle(img, (xmin, ymin), (xmax, ymax), color, 2)
    cv2.putText(img, label, (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

# 저장
output_path = image_path.replace('.png', '_result.jpg').replace('.jpg', '_result.jpg')
cv2.imwrite(output_path, img)
print(f" 저장 완료: {output_path}")

# 시각화 (BGR → RGB)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
plt.figure(figsize=(10, 8))
plt.imshow(img_rgb)
plt.axis('off')
plt.title("YOLO Detection Result")
plt.show()
