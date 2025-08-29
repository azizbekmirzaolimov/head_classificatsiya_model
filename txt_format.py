import os
import json
from PIL import Image

# YOLO uchun class mapping
class_map = {
    "face": 0,  
}

def convert_labelme_json_to_yolo(json_file_path, output_txt_path):
    try:
        with open(json_file_path, 'r') as f:
            data = json.load(f)
    except json.JSONDecodeError:
        print(f" JSON o'qishda xatolik: {json_file_path}, o'tkazildi.")
        return

    shapes = data.get('shapes', [])
    if not shapes:
        print(f" JSON fayl bo‘sh: {json_file_path}, o'tkazildi.")
        return

    # Rasm yo'li
    img_path = data.get('imagePath', None)
    if img_path is None:
        print(f" imagePath yo'q: {json_file_path}, o'tkazildi.")
        return

    # Rasmning to'liq yo'li
    json_folder = os.path.dirname(json_file_path)
    img_full_path = os.path.normpath(os.path.join(json_folder, img_path))

    try:
        with Image.open(img_full_path) as img:
            img_width, img_height = img.size
    except Exception as e:
        print(f" Rasmni ochishda xatolik: {img_full_path}, sababi: {e}")
        return

    yolo_lines = []
    for shape in shapes:
        label = shape['label']
        if label not in class_map:
            continue

        class_id = class_map[label]
        points = shape['points']
        x_min = points[0][0]
        y_min = points[0][1]
        x_max = points[1][0]
        y_max = points[1][1]

        x_center = ((x_min + x_max) / 2) / img_width
        y_center = ((y_min + y_max) / 2) / img_height
        width = (x_max - x_min) / img_width
        height = (y_max - y_min) / img_height

        yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    with open(output_txt_path, 'w') as out_f:
        out_f.write("\n".join(yolo_lines))
    print(f" Converted: {json_file_path} -> {output_txt_path}")


def convert_all_json_in_folder(json_folder, txt_folder):
    os.makedirs(txt_folder, exist_ok=True)
    json_files = [f for f in os.listdir(json_folder) if f.endswith('.json')]

    for json_file in json_files:
        json_path = os.path.join(json_folder, json_file)
        txt_file = json_file.replace('.json', '.txt')
        txt_path = os.path.join(txt_folder, txt_file)

        convert_labelme_json_to_yolo(json_path, txt_path)


if __name__ == "__main__":
    # Folders ni sozlash
    folders = [
        ("dataset/labels/train", "dataset/labels/train"),
        ("dataset/labels/val", "dataset/labels/val"),
    ]

    for json_folder, txt_folder in folders:
        convert_all_json_in_folder(json_folder, txt_folder)
