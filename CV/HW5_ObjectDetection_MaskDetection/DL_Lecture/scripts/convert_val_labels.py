import os
from bs4 import BeautifulSoup
from PIL import Image

def convert_val_xml_to_yolo(xml_folder, img_folder, output_folder, class_name_mapping):
    os.makedirs(output_folder, exist_ok=True)

    xml_files = [f for f in os.listdir(xml_folder) if f.endswith('.xml')]

    for xml_file in xml_files:
        xml_path = os.path.join(xml_folder, xml_file)
        with open(xml_path, 'r', encoding='utf-8') as f:
            data = f.read()
            soup = BeautifulSoup(data, "html.parser")

        img_filename = soup.find('filename').text
        img_path = os.path.join(img_folder, img_filename)

        if not os.path.exists(img_path):
            print(f"Warning: Image {img_filename} not found, skipping...")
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

            x_center = ((xmin + xmax) / 2) / width
            y_center = ((ymin + ymax) / 2) / height
            bbox_width = (xmax - xmin) / width
            bbox_height = (ymax - ymin) / height

            yolo_labels.append(f"{label} {x_center:.6f} {y_center:.6f} {bbox_width:.6f} {bbox_height:.6f}")

        txt_filename = xml_file.replace('.xml', '.txt')
        output_path = os.path.join(output_folder, txt_filename)
        with open(output_path, 'w') as out_f:
            out_f.write('\n'.join(yolo_labels))

    print(f" 변환 완료 : 총 {len(xml_files)}개 파일 처리됨.")

if __name__ == '__main__':
    class_name_mapping = {
        'without_mask': 0,
        'with_mask': 1,
        'mask_weared_incorrect': 2
    }

    xml_folder = 'C:/Users/Catholic/PycharmProjects/PythonProject/DL_Lecture/data/mask_archive/val_annotations'  # val용 xml 폴더
    img_folder = 'C:/Users/Catholic/PycharmProjects/PythonProject/DL_Lecture/data/mask_archive/val_images'       # val용 이미지 폴더
    output_folder = 'C:/Users/Catholic/PycharmProjects/PythonProject/DL_Lecture/data/mask_archive/val_labels'     # 변환된 txt 저장할 폴더

    convert_val_xml_to_yolo(xml_folder, img_folder, output_folder, class_name_mapping)
