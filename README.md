
# Crops Field Classifier (ViT Based)

This repository implements an advanced image classification system based on the **Vision Transformer (ViT)** architecture, specifically designed for identifying crops from field imagery. By leveraging transfer learning and regularization techniques like Label Smoothing, this system achieves high-precision classification even with complex field backgrounds and limited samples.

## 🚀 Key Features

* **State-of-the-Art Architecture**: Utilizes the `vit_base_patch16_224` pre-trained model from the `timm` library as the backbone.
* **Hierarchical Data Splitting**: Includes `split.py`, a utility to split raw datasets into training and testing sets while preserving nested folder structures.
* **Advanced Regularization**: Implements `LabelSmoothingCrossEntropy` to prevent over-confidence and improve the model's generalization capabilities on unseen data.
* **Robust Data Augmentation**: Integrates a comprehensive pipeline including Random Resized Cropping, Color Jitter, Horizontal Flipping, and Gaussian Blur to simulate varied field lighting conditions.
* **Comprehensive Analytics**: Automated training logs and built-in Confusion Matrix visualization to facilitate in-depth error analysis between crop categories.

## 🛠️ Technical Details

### 1. Model Architecture

Unlike traditional CNNs, the Vision Transformer treats image patches as tokens. The system uses a transformer encoder with Self-Attention mechanisms to capture global dependencies within the crop images.

### 2. Loss Function (Label Smoothing)

The project employs **Label Smoothing Cross-Entropy**. This technique regularizes the model by replacing "hard" 0/1 targets with a weighted mixture of the target class and a uniform distribution across all classes.



## 📂 Repository Structure

* `ViT.ipynb`: The primary pipeline for model loading, fine-tuning, and evaluation.
* `split.py`: A preprocessing script to distribute images from `crops_image/` into `train_image/` and `test_image/`.
* `label_smoothing.py`: Implementation of the custom Label Smoothing loss module.
* `log/`: Directory for storing training histories and periodic model checkpoints.
* `.gitignore`: Configured to exclude large datasets and `.pth` weight files.

## 💻 Usage Instructions



### Training & Evaluation

Open `ViT.ipynb` in a Jupyter environment and run all cells. The notebook is configured to use **DataParallel** for multi-GPU acceleration (defaulting to CUDA devices `0, 1`).

## 📊 Performance

Upon completion, the system generates a Confusion Matrix to evaluate classification accuracy across the 11 crop types:

* **Validation Accuracy**: Consistently reaches approximately **96.82%**.
* **Misclassification Analysis**: Error logs are exported to `misclassified_images.txt`, detailing the specific file paths and the incorrect labels assigned by the model for further dataset debugging.

