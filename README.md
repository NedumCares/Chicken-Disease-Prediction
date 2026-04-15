# 🐔 Automated Chicken Disease Classification

This project implements a high-precision diagnostic system for poultry health management using **Deep Transfer Learning** and **Vision Transformers (ViT)**. By analyzing fecal images, the model can identify four distinct categories of health status, enabling early intervention and disease control.

## 📊 Dataset Overview
The dataset consists of several thousand fecal images categorized into four main classes: **Healthy, Coccidiosis, Salmonella, and New Castle Disease (NCD)**. 

### Data Samples
Below are representative samples from our dataset used for training and validation:

![Data Samples](datasample.jpg)

### Class Distribution
To ensure a robust model, we analyzed the data distribution. While some classes are more prevalent (Salmo, Cocci), our use of **5-Fold Cross-Validation** and specific data augmentations helps the model generalize across all categories.

| Data Visualization | Description |
| :--- | :--- |
| ![Distribution Donut](percentagedistribution.png) | **Percentage Distribution:** A breakdown of class representation within the dataset. |
| ![Disease Category Bar](DiseaseCategory.png) | **Disease Categories:** Count-based distribution showing the scale of images per pathogen. |

## 🏗️ Model Architecture
I developed two distinct pipelines to compare performance between traditional Convolutional Neural Networks and modern Transformer architectures:

1. **ResNet50:** A deep residual network fine-tuned by unfreezing the final convolutional blocks and the classification head.
2. **Vision Transformer (ViT-B/16):** A global attention-based model that treats images as sequences of patches.

### Key Technical Features:
* **K-Fold Cross-Validation (K=5):** Used to minimize bias and ensure the model performs consistently across different data subsets.
* **Fine-Tuning:** Strategically unfroze the last two trainable layers/blocks to adapt ImageNet weights to specific poultry pathogens.
* **Metrics:** Evaluation based on Accuracy, Precision, Recall, and F1-Score to handle class imbalances effectively.

## 📈 Performance Results
The models achieved high accuracy (98%+) with robust learning curves, as shown in the training logs.

*(Tip: You can add your Loss Curve image here too!)*

## 🚀 How to Use
1. Clone the repository: `git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git`
2. Install dependencies: `pip install torch torchvision seaborn scikit-learn`
3. Run the training script or load the `best_resnet50_model.pth` for inference.
