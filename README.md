# Neural Networks from Scratch

This repository contains a collection of Jupyter Notebooks that cover the concepts of neural networks from the basics to advanced topics. Each notebook includes explanations, implementation code, and practical examples.

---

## Notebook catalog

| Track | Available notebooks |
|---|---|
| Introduction | [What is a Neural Network](1_Introduction/1_What_is_a_Neural_Network.ipynb) · [History of Neural Networks](1_Introduction/2_History_of_Neural_Networks.ipynb) · [Applications of Neural Networks](1_Introduction/3_Applications_of_Neural_Networks.ipynb) |
| Basics | [Perceptron](2_Basics/1_Perceptron/Perceptron.ipynb) · [Activation Functions](2_Basics/2_Activation_Functions/Activation_Functions.ipynb) · [Gradient Descent](2_Basics/3_Gradient_Descent/Gradient_Descent.ipynb) |
| Building blocks | [Forward Propagation](3_Building%20Blocks/1_Forward%20Propagation/Forward%20Propagation.ipynb) · [Backpropagation](3_Building%20Blocks/2_Backpropagation/Backpropagation.ipynb) · [Loss Functions](3_Building%20Blocks/3_Loss%20Functions/Loss%20Functions.ipynb) |
| Implementations | [Simple Neural Network](4_Implementing%20Neural%20Networks/1_Simple_Neural_Network/Simple%20Neural%20Network.ipynb) · [Deep Neural Network](4_Implementing%20Neural%20Networks/2_Deep_Neural_Network/Deep%20Neural%20Network.ipynb) · [Convolutional Neural Network](4_Implementing%20Neural%20Networks/3_Convolutional_Neural_Network/Convolutional%20Neural%20Network.ipynb) |

Advanced topics and projects are currently marked [in progress](5_Advanced%20Topics/) and [in progress](6_Projects/), respectively. Notebook presence does not establish that all cells have been independently executed.

## How to use

```bash
git clone https://github.com/AliRezaKhatibi/Neural-networks-from-scratch.git
cd Neural-networks-from-scratch
python -m pip install jupyter numpy pandas matplotlib
jupyter notebook
```

Open an available notebook and inspect its imports for any additional framework dependencies.

## Contributing

Corrections, reproducible examples, and explanations are welcome through issues or pull requests. Please include the notebook path, environment and steps to reproduce any reported problem.

## Verifying backpropagation

Before training a from-scratch implementation, use a small deterministic batch and compare the analytical gradient of a scalar loss with a central finite difference, `(L(theta+h)-L(theta-h))/(2*h)`. Use float64, start with `h=1e-5`, and compare absolute as well as relative error. Disable stochastic layers while checking, avoid nondifferentiable points such as ReLU at zero, and repeat for representative weights and biases. A successful check is evidence for the tested configuration, not a proof of correctness for all inputs.

## Runnable example

With NumPy installed, run [`examples/gradient_check.py`](examples/gradient_check.py) from the repository root:

```bash
python examples/gradient_check.py
```
