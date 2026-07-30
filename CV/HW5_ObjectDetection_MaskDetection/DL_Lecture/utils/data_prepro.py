import os
from bs4 import BeautifulSoup
from PIL import Image

def convert_xml_to_yolo(xml_folder, img_folder, output_folder, class_name_mapping):
    os.makedirs(output_folder, exist_ok=True)

    xml_files = [f for f in os.listdir(xml_folder) if f.endswith('.xml')]

    for xml_file in xml_files:
        xml_path = os.path.join(xml_folder, xml_file)
        with open(xml_path) as f:
            data = f.read()
            soup = BeautifulSoup(data, "html.parser")

        img_filename = soup.find('filename').text
        img_path = os.path.join(img_folder, img_filename)

        # 이미지 크기 읽기
        if not os.path.exists(img_path):
            print(f"Image {img_filename} not found, skipping.")
            continue

        with Image.open(img_path) as img:
            width, height = img.size

        objects = soup.find_all("object")

        yolo_labels = []
        for obj in objects:
            label_name = obj.find('name').text
            if label_name not in class_name_mapping:
                continue
            label = class_name_mapping[label_name]

            xmin = float(obj.find('xmin').text)
            ymin = float(obj.find('ymin').text)
            xmax = float(obj.find('xmax').text)
            ymax = float(obj.find('ymax').text)

            # YOLO 포맷 변환 (정규화)
            x_center = ((xmin + xmax) / 2) / width
            y_center = ((ymin + ymax) / 2) / height
            bbox_width = (xmax - xmin) / width
            bbox_height = (ymax - ymin) / height

            yolo_labels.append(f"{label} {x_center:.6f} {y_center:.6f} {bbox_width:.6f} {bbox_height:.6f}")

        # 저장
        if yolo_labels:
            txt_filename = xml_file.replace('.xml', '.txt')
            output_path = os.path.join(output_folder, txt_filename)
            with open(output_path, 'w') as out_f:
                out_f.write('\n'.join(yolo_labels))

if __name__ == '__main__':
    class_name_mapping = {
        'without_mask': 0,
        'with_mask': 1,
        'mask_weared_incorrect': 2
    }

    # --- Train 데이터 변환 ---
    train_xml_folder = 'C:/Users/Catholic/PycharmProjects/PythonProject/DL_Lecture/data/mask_archive/annotations'
    train_img_folder = 'C:/Users/Catholic/PycharmProjects/PythonProject/DL_Lecture/data/mask_archive/images'
    train_output_folder = 'C:/Users/Catholic/PycharmProjects/PythonProject/DL_Lecture/data/mask_archive/labels'

    print("Converting Train Annotations...")
    convert_xml_to_yolo(train_xml_folder, train_img_folder, train_output_folder, class_name_mapping)

    # --- Validation 데이터 변환 ---
    val_xml_folder = 'C:/Users/Catholic/PycharmProjects/PythonProject/DL_Lecture/data/mask_archive/val_annotations'
    val_img_folder = 'C:/Users/Catholic/PycharmProjects/PythonProject/DL_Lecture/data/mask_archive/val_images'
    val_output_folder = 'C:/Users/Catholic/PycharmProjects/PythonProject/DL_Lecture/data/mask_archive/val_labels'

    print("Converting Validation Annotations...")
    convert_xml_to_yolo(val_xml_folder, val_img_folder, val_output_folder, class_name_mapping)

    print(" 라벨 변환 완료")
