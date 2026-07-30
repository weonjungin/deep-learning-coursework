import torch
import cv2
import numpy as np
import os
from xml.etree.ElementTree import Element, SubElement, ElementTree

# YOLOv5 모델 로드 (로컬)
def load_yolo():
    yolov5_path = os.path.abspath('../yolov5')
    model = torch.hub.load(yolov5_path, 'yolov5s', source='local', trust_repo=True)
    return model

# 이미지에서 객체 감지
def detect_objects(image_path, model):
    img = cv2.imread(image_path)
    results = model(img)
    boxes = results.xyxy[0].cpu().numpy()  # [xmin, ymin, xmax, ymax, conf, class]
    class_ids = results.pred[0][:, -1].cpu().numpy()
    confidences = results.pred[0][:, 4].cpu().numpy()
    return class_ids, confidences, boxes, img.shape[1], img.shape[0]

# YOLO 형식의 TXT 파일 생성
def create_yolo_txt(class_ids, boxes, width, height, image_name):
    txt_path = image_name.replace('.png', '.txt')  # 또는 .jpg, 확장자에 따라 변경
    with open(txt_path, 'w') as f:
        for i in range(len(boxes)):
            xmin, ymin, xmax, ymax, conf, class_id = boxes[i]
            center_x = (xmin + xmax) / 2 / width
            center_y = (ymin + ymax) / 2 / height
            box_width = (xmax - xmin) / width
            box_height = (ymax - ymin) / height
            f.write(f"{int(class_id)} {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}\n")

# Pascal VOC 형식의 XML 파일 생성
def create_xml(image_path, class_ids, boxes, width, height):
    root = Element("annotation")
    folder = SubElement(root, "folder")
    folder.text = "images"
    filename = SubElement(root, "filename")
    filename.text = os.path.basename(image_path)

    size = SubElement(root, "size")
    SubElement(size, "width").text = str(width)
    SubElement(size, "height").text = str(height)
    SubElement(size, "depth").text = "3"

    for i in range(len(boxes)):
        obj = SubElement(root, "object")
        SubElement(obj, "name").text = "person"  # 필요시 class_names[int(class_ids[i])]로 변경
        bndbox = SubElement(obj, "bndbox")
        SubElement(bndbox, "xmin").text = str(int(boxes[i][0]))
        SubElement(bndbox, "ymin").text = str(int(boxes[i][1]))
        SubElement(bndbox, "xmax").text = str(int(boxes[i][2]))
        SubElement(bndbox, "ymax").text = str(int(boxes[i][3]))

    tree = ElementTree(root)
    tree.write(image_path.replace('.png', '.xml'))  # 또는 .jpg

# 메인 함수
def main(image_path):
    model = load_yolo()
    class_ids, confidences, boxes, width, height = detect_objects(image_path, model)
    create_yolo_txt(class_ids, boxes, width, height, image_path)
    create_xml(image_path, class_ids, boxes, width, height)

# 이미지 경로
image_path = "C:/Users/Catholic/PycharmProjects/PythonProject/DL_Lecture/data/test_image.png"
main(image_path)
