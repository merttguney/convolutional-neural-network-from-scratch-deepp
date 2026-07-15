# Convolutional Neural Network From Scratch (NumPy)

A Convolutional Neural Network (CNN) implemented entirely **from scratch using only NumPy**, without relying on deep learning frameworks such as TensorFlow, PyTorch, or Keras.

This project demonstrates the complete implementation of a CNN pipeline, including convolution, activation, pooling, forward propagation, backpropagation, parameter updates, and multi-class image classification.

---

## Features

- Built entirely with **NumPy**
- Custom Convolution Layer
- ReLU Activation
- Max Pooling Layer
- Fully Connected Layer
- Softmax Output Layer
- Cross Entropy Loss
- Forward Propagation
- Backpropagation
- Gradient Descent Optimization
- Multi-class Image Classification
- Image Preprocessing Pipeline
- Dataset Caching (.npz)
- Training & Evaluation

---

## Project Structure

```
CNN_DEEPP/
│
├── cnn_from_scratch.py
├── README.md
├── requirements.txt
├── .gitignore
│
└── data/
    ├── Train/
    │   ├── actinic keratosis/
    │   ├── basal cell carcinoma/
    │   ├── dermatofibroma/
    │   ├── melanoma/
    │   ├── nevus/
    │   ├── pigmented benign keratosis/
    │   ├── seborrheic keratosis/
    │   ├── squamous cell carcinoma/
    │   └── vascular lesion/
    │
    └── Test/
        ├── actinic keratosis/
        ├── basal cell carcinoma/
        ├── dermatofibroma/
        ├── melanoma/
        ├── nevus/
        ├── pigmented benign keratosis/
        ├── seborrheic keratosis/
        ├── squamous cell carcinoma/
        └── vascular lesion/
```

---

## CNN Architecture

```
Input Image
      │
Convolution
      │
ReLU
      │
Max Pooling
      │
Flatten
      │
Fully Connected
      │
Softmax
      │
Prediction
```

---

## Training Pipeline

```
Load Images
      │
Resize Images
      │
Normalize Pixels
      │
Create Dataset Cache
      │
Forward Propagation
      │
Cross Entropy Loss
      │
Backpropagation
      │
Gradient Descent
      │
Model Evaluation
```

---

## Dataset

The model is trained using the **ISIC (International Skin Imaging Collaboration)** skin lesion dataset for multi-class skin disease classification.

### Classes

- Actinic Keratosis
- Basal Cell Carcinoma
- Dermatofibroma
- Melanoma
- Nevus
- Pigmented Benign Keratosis
- Seborrheic Keratosis
- Squamous Cell Carcinoma
- Vascular Lesion

The dataset can be obtained from the official **ISIC Archive**.

---

## Technologies

- Python
- NumPy

---

## Learning Objectives

The primary goal of this project is to understand how Convolutional Neural Networks work internally by implementing every major component manually.

Concepts covered include:

- Convolution Operation
- Feature Maps
- ReLU Activation
- Max Pooling
- Flatten Layer
- Fully Connected Networks
- Softmax Classification
- Cross Entropy Loss
- Gradient Descent
- Backpropagation
- Multi-class Image Classification

---

## Future Improvements

- He/Xavier Initialization
- Adam Optimizer
- Batch Normalization
- Dropout
- Data Augmentation
- Learning Rate Scheduler
- Multiple Convolution Blocks
- GPU Support
- Model Checkpointing
- Training Visualization

---

## Requirements

Install the required dependencies:

```bash
pip install numpy pillow
```

---

## Running the Project

```bash
python cnn_from_scratch.py
```

