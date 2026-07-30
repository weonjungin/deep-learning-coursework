import os
import xml.etree.ElementTree as ET

# 클래스 리스트
CLASSES = ['no_mask', 'improperly', 'mask']

def convert_bbox(size, box):
    """ xml bounding box를 yolo 형식으로 변환 """
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[2]) / 2.0
    y = (box[1] + box[3]) / 2.0
    w = box[2] - box[0]
    h = box[3] - box[1]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

def convert_annotation(xml_folder_path, output_folder_path):
    if not os.path.exists(output_folder_path):
        os.makedirs(output_folder_path)

    xml_files = [f for f in os.listdir(xml_folder_path) if f.endswith('.xml')]

    for xml_file in xml_files:
        tree = ET.parse(os.path.join(xml_folder_path, xml_file))
        root = tree.getroot()

        size = root.find('size')
        w = int(size.find('width').text)
        h = int(size.find('height').text)

        output_lines = []

        for obj in root.iter('object'):
            cls = obj.find('name').text
            if cls not in CLASSES:
                continue
            cls_id = CLASSES.index(cls)
            xmlbox = obj.find('bndbox')
            b = (
                float(xmlbox.find('xmin').text),
                float(xmlbox.find('ymin').text),
                float(xmlbox.find('xmax').text),
                float(xmlbox.find('ymax').text)
            )
            bb = convert_bbox((w, h), b)
            output_lines.append(f"{cls_id} " + " ".join([str(round(a, 6)) for a in bb]))

        output_file_path = os.path.join(output_folder_path, xml_file.replace('.xml', '.txt'))
        with open(output_file_path, 'w') as out_file:
            for line in output_lines:
                out_file.write(line + '\n')

if __name__ == "__main__":
    xml_folder_path = '/mnt/data/mask_archive_unzipped/annotations'  # XML 파일 경로
    output_folder_path = '/mnt/data/mask_archive_unzipped/labels'     # TXT 파일 저장 경로

    convert_annotation(xml_folder_path, output_folder_path)
    print("변환이 완료되었습니다.")
