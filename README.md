# Neural Networks from Scratch

This repository contains a collection of Jupyter Notebooks that cover the concepts of neural networks from the basics to advanced topics. Each notebook includes explanations, implementation code, and practical examples.

---

## **Table of Contents**

### **1. Introduction**
- **What_is_a_Neural_Network.ipynb:** Definition of neural networks and their applications.
- **History_of_Neural_Networks.ipynb:** History and evolution of neural networks.
- **Applications_of_Neural_Networks.ipynb:** Real-world applications of neural networks.

### **2. Basics**
- **Perceptron.ipynb:** Implementation of a simple perceptron.
- **Activation_Functions.ipynb:** Introduction and implementation of activation functions (Sigmoid, ReLU, Tanh).
- **Gradient_Descent.ipynb:** Explanation and implementation of the Gradient Descent algorithm.

### **3. Building Blocks**
- **Forward_Propagation.ipynb:** Explanation and implementation of forward propagation.
- **Backpropagation.ipynb:** Explanation and implementation of backpropagation.
- **Loss_Functions.ipynb:** Introduction and implementation of loss functions (MSE, Cross-Entropy).

### **4. Implementing Neural Networks**
- **Simple_Neural_Network.ipynb:** Implementation of a simple neural network from scratch.
- **Deep_Neural_Network.ipynb:** Implementation of a deep neural network.
- **Convolutional_Neural_Network.ipynb:** Implementation of a convolutional neural network (CNN).

### **5. Advanced Topics**
- **Regularization.ipynb:** Regularization techniques such as Dropout and L2.
- **Optimizers.ipynb:** Introduction to optimizers like Adam and RMSprop.
- **Transfer_Learning.ipynb:** Explanation and implementation of transfer learning.

### **6. Projects**
- **MNIST_Classification.ipynb:** Classification of MNIST images using neural networks.
- **Image_Style_Transfer.ipynb:** Image style transfer using neural networks.
- **Sentiment_Analysis.ipynb:** Sentiment analysis of text using neural networks.

---

## **How to Use**

### **Prerequisites**
To run the notebooks, you need to install the following libraries:
- **Python 3.x**
- **NumPy**
- **Pandas**
- **Matplotlib**
- **TensorFlow/PyTorch**

You can install the required libraries using the following command:
```bash
python -m pip install jupyter numpy pandas matplotlib tensorflow torch
```

Run `jupyter notebook` from the cloned repository and open the available notebooks. Check individual notebook imports before running them.

## Documented repository structure

```text
Neural-Networks-From-Scratch/
│
├── 1-Introduction/
│   ├── What_is_a_Neural_Network.ipynb
│   ├── History_of_Neural_Networks.ipynb
│   └── Applications_of_Neural_Networks.ipynb
│
├── 2-Basics/
│   ├── Perceptron.ipynb
│   ├── Activation_Functions.ipynb
│   └── Gradient_Descent.ipynb
│
├── 3-Building_Blocks/
│   ├── Forward_Propagation.ipynb
│   ├── Backpropagation.ipynb
│   └── Loss_Functions.ipynb
│
├── 4-Implementing_Neural_Networks/
│   ├── Simple_Neural_Network.ipynb
│   ├── Deep_Neural_Network.ipynb
│   └── Convolutional_Neural_Network.ipynb
│
├── 5-Advanced_Topics/
│   ├── Regularization.ipynb
│   ├── Optimizers.ipynb
│   └── Transfer_Learning.ipynb
│
├── 6-Projects/
│   ├── MNIST_Classification.ipynb
│   ├── Image_Style_Transfer.ipynb
│   └── Sentiment_Analysis.ipynb
│
└── README.md
```

## Contributing

Corrections, reproducible examples, and explanations are welcome through issues or pull requests. Please include the notebook path, environment and steps to reproduce any reported problem.

## Verifying backpropagation

Before training a from-scratch implementation, use a small deterministic batch and compare the analytical gradient of a scalar loss with a central finite difference, `(L(theta+h)-L(theta-h))/(2*h)`. Use float64, start with `h=1e-5`, and compare absolute as well as relative error. Disable stochastic layers while checking, avoid nondifferentiable points such as ReLU at zero, and repeat for representative weights and biases. A successful check is evidence for the tested configuration, not a proof of correctness for all inputs.

## Runnable example

With NumPy installed, run [`examples/gradient_check.py`](examples/gradient_check.py) from the repository root:

```bash
python examples/gradient_check.py
```
