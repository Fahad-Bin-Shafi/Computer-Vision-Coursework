# Computer Vision Coursework

A lab series from my Computer Vision course at COMSATS University Islamabad, covering classical computer vision (filtering, edge detection, HOG, SIFT) and deep learning (transfer learning, CNN analysis), mostly on medical-imaging datasets. Each lab is a self-contained Jupyter notebook with its own README covering the dataset, method, results, and limitations.

**Author:** Fahad Bin Shafi · [GitHub profile](https://github.com/Fahad-Bin-Shafi)

## Labs

| Lab | Topic | Highlights |
|---|---|---|
| [Lab 1](Lab1) | Transfer learning vs. deep features + classical ML | VGG16, ResNet18, EfficientNet-B0 vs. ResNet18 features with 7 classical classifiers on ISIC (9 classes) |
| [Lab 2](Lab02) | Does image filtering help skin-lesion classification? | 3 CNNs × 6 filter conditions (18 runs) on HAM10000, lesion-level split |
| [Lab 3](Lab%2003) | Edge detection and its effect on classification | Sobel, Prewitt, Laplacian, LoG, Canny; noise robustness; ISIC 2019 (24,211 images) |
| [Lab 4](Lab%2004) | Skin-lesion boundary detection with Canny | Filtering + Canny to estimate lesion area and perimeter |
| [Lab 5](Lab05_HOG_Defect_Detection.ipynb) | HOG-based defect detection | Notebook |
| [Lab 6](LAB%2006) | Landmark recognition with SIFT | Ratio test, RANSAC homography, unknown-landmark rejection |
| [Lab 7](Lab%2007) | Genetic-algorithm HOG feature selection | Pneumonia vs. normal chest X-rays; 71.5% fewer features, +3.27 pp macro-F1 |
| [Lab 9](CV%20LAB%2009) | Project notebook and [research abstract](Lab%2009%20Research%20Abstract) | Notebook and paper (PDF) |
| [Lab 12](Lab%2012) | CNN feature visualization and parameter audit | Conv/ReLU/pooling feature maps; Keras parameter counts verified by hand |
| [Lab Mid](LAB%20MID) | HOG vs. SIFT on blood-cell images | BloodMNIST, 4 classes, LinearSVC, robustness to rotation and noise |

## Tech

Python · PyTorch · TensorFlow/Keras · scikit-learn · XGBoost · OpenCV · scikit-image · NumPy · Pandas · Matplotlib · Google Colab · Kaggle

## Running the notebooks

Open any notebook in Google Colab (GPU runtime recommended for the deep-learning labs). Datasets are downloaded inside the notebooks (mostly via `kagglehub`); see each lab's README for the exact dataset and setup.
