"""Check a two-layer tanh network against central finite differences."""
import numpy as np


def loss_and_gradient(theta, x, y):
    theta, x, y = (np.asarray(a, dtype=np.float64) for a in (theta, x, y))
    if theta.shape != (4,) or x.ndim != 1 or y.shape != x.shape or not x.size:
        raise ValueError('Expected four parameters and matching nonempty one-dimensional inputs')
    if not all(np.isfinite(a).all() for a in (theta, x, y)):
        raise ValueError('Inputs must be finite')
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
    for args in ((theta, [], []), (theta, x, y[:, None]), (theta[:3], x, y), (theta, [np.nan], [0])):
        try:
            loss_and_gradient(*args)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid gradient input accepted')
    _, analytical = loss_and_gradient(theta, x, y)
    h = 1e-5
    numerical = np.array([(loss_and_gradient(theta + h*d, x, y)[0] -
                           loss_and_gradient(theta - h*d, x, y)[0])/(2*h)
                          for d in np.eye(theta.size)])
    np.testing.assert_allclose(analytical, numerical, rtol=1e-7, atol=1e-9)
    print('Maximum absolute error:', np.max(np.abs(analytical - numerical)))


if __name__ == '__main__':
    main()
