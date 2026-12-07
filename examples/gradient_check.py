"""Check a two-layer tanh network against central finite differences."""
import numpy as np


def loss_and_gradient(theta, x, y):
    w, b, v, c = theta
    h = np.tanh(w * x + b)
    error = v * h + c - y
    upstream = error * v * (1 - h**2)
    gradient = np.array([np.mean(upstream * x), np.mean(upstream),
                         np.mean(error * h), np.mean(error)])
    return 0.5 * np.mean(error**2), gradient


def main():
    theta = np.array([0.3, -0.1, 0.7, 0.2], dtype=np.float64)
    x = np.array([-1.0, 0.5, 2.0])
    y = np.array([0.2, -0.4, 0.8])
    _, analytical = loss_and_gradient(theta, x, y)
    h = 1e-5
    numerical = np.array([(loss_and_gradient(theta + h*d, x, y)[0] -
                           loss_and_gradient(theta - h*d, x, y)[0])/(2*h)
                          for d in np.eye(theta.size)])
    np.testing.assert_allclose(analytical, numerical, rtol=1e-7, atol=1e-9)
    print('Maximum absolute error:', np.max(np.abs(analytical - numerical)))


if __name__ == '__main__':
    main()
