import os
import shutil
import random


def create_folder_structure(output_folder, subfolder):
    folder_path = os.path.join(output_folder, subfolder)
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

def split_dataset_with_subfolders(image_folder, train_folder, test_folder, split_ratio=0.8):
    for root, dirs, files in os.walk(image_folder):
        relative_path = os.path.relpath(root, image_folder)
        
        if not files:
            continue

        create_folder_structure(train_folder, relative_path)
        create_folder_structure(test_folder, relative_path)

        image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]

        random.shuffle(image_files)

        split_point = int(len(image_files) * split_ratio)

        train_files = image_files[:split_point]
        test_files = image_files[split_point:]

        for file in train_files:
            src_file = os.path.join(root, file)
            dst_file = os.path.join(train_folder, relative_path, file)
            shutil.copy(src_file, dst_file)

        for file in test_files:
            src_file = os.path.join(root, file)
            dst_file = os.path.join(test_folder, relative_path, file)
            shutil.copy(src_file, dst_file)

        print(f"{relative_path}: 訓練集圖片數量: {len(train_files)}, 測試集圖片數量: {len(test_files)}")

image_folder = 'ViT/crops_image'
train_folder = 'ViT/train_image'
test_folder = 'ViT/test_image'

split_dataset_with_subfolders(image_folder, train_folder, test_folder)