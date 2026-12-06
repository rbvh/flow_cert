import jax
import jax.numpy as jnp
import numpy as np


class Gaussian:
    """Two-dimensional Gaussian with a full positive-definite covariance."""
    dim = 2

    def __init__(self, mean=(0., 0.), covariance=((1., 0.), (0., 1.))):
        mean, covariance = np.asarray(mean, dtype=np.float32), np.asarray(covariance, dtype=np.float32)
        if (mean.shape != (2,) or covariance.shape != (2, 2)
                or not np.isfinite(mean).all() or not np.isfinite(covariance).all()
                or not np.allclose(covariance, covariance.T, rtol=0, atol=1e-6)):
            raise ValueError("Need a finite mean and symmetric 2x2 covariance.")
        try:
            factor = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as error:
            raise ValueError("Covariance must be positive definite.") from error
        self.mean, self.covariance, self.factor = map(jnp.asarray, (mean, covariance, factor))

    def sample(self, rng, n):
        return self.mean + jax.random.normal(rng, (n, 2), dtype=jnp.float32) @ self.factor.T

    def log_prob(self, x):
        z = (jnp.asarray(x) - self.mean) @ jnp.linalg.inv(self.factor).T
        return -.5*jnp.sum(z*z, axis=-1) - jnp.log(2*jnp.pi) - jnp.log(jnp.diag(self.factor)).sum()

    def to_dict(self):
        return {"type": "gaussian", "mean": self.mean.tolist(), "covariance": self.covariance.tolist()}


class WavyGaussian:
    """Exact nonlinear target: x=s_x*z_1, y=s_y*z_2+A*sin(omega*x).

    The triangular map has constant determinant s_x*s_y. The bounded bend
    creates a narrow curved density while preserving Gaussian tail scales.
    """
    dim = 2

    def __init__(self, x_scale=1.4, y_scale=.25, amplitude=1.2, frequency=1.6):
        values = np.asarray([x_scale, y_scale, amplitude, frequency], dtype=np.float32)
        if not np.isfinite(values).all() or x_scale <= 0 or y_scale <= 0 or frequency <= 0:
            raise ValueError("Need finite parameters, positive scales and positive frequency.")
        self.x_scale, self.y_scale, self.amplitude, self.frequency = map(float, values)

    def sample(self, rng, n):
        z = jax.random.normal(rng, (n, 2), dtype=jnp.float32)
        x = self.x_scale*z[:, 0]
        y = self.y_scale*z[:, 1] + self.amplitude*jnp.sin(self.frequency*x)
        return jnp.stack((x, y), axis=-1)

    def log_prob(self, x):
        x = jnp.asarray(x)
        z0 = x[..., 0]/self.x_scale
        z1 = (x[..., 1]-self.amplitude*jnp.sin(self.frequency*x[..., 0]))/self.y_scale
        return -.5*(z0*z0+z1*z1) - jnp.log(2*jnp.pi*self.x_scale*self.y_scale)

    def to_dict(self):
        return {"type": "wavy_gaussian", "x_scale": self.x_scale, "y_scale": self.y_scale,
                "amplitude": self.amplitude, "frequency": self.frequency}


class GaussianMixture:
    """2D isotropic components with configurable centers, scales and weights."""
    dim = 2

    def __init__(self, centers=None, scales=0.4, weights=None):
        if centers is None:
            angles = np.arange(8) * (2.0 * np.pi / 8)
            centers = 2.0 * np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        centers = np.asarray(centers, dtype=np.float32)
        if centers.ndim != 2 or centers.shape[1] != 2 or len(centers) == 0:
            raise ValueError("centers must have shape (n_components, 2).")
        n = len(centers)
        scales = np.broadcast_to(np.asarray(scales, dtype=np.float32), (n,))
        weights = np.ones(n, dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
        if (weights.shape != (n,) or not np.isfinite(centers).all()
                or not np.isfinite(scales).all() or not (scales > 0).all()
                or not np.isfinite(weights).all() or not (weights > 0).all()):
            raise ValueError("Mixture parameters must be finite, with positive scales and weights.")
        self.centers = jnp.asarray(centers)
        self.scales = jnp.asarray(scales)
        self.weights = jnp.asarray((weights / weights.max()) / (weights / weights.max()).sum())

    def sample(self, rng, n):
        rng_index, rng_noise = jax.random.split(rng)
        index = jax.random.categorical(rng_index, jnp.log(self.weights), shape=(n,))
        noise = jax.random.normal(rng_noise, (n, self.dim), dtype=jnp.float32)
        return self.centers[index] + self.scales[index, None] * noise

    def log_prob(self, x):
        delta = (x[..., None, :] - self.centers) / self.scales[:, None]
        components = (
            -0.5 * jnp.sum(delta**2, axis=-1)
            - 0.5 * self.dim * jnp.log(2.0 * jnp.pi)
            - self.dim * jnp.log(self.scales)
            + jnp.log(self.weights)
        )
        return jax.scipy.special.logsumexp(components, axis=-1)

    def to_dict(self):
        return {
            "centers": self.centers.tolist(),
            "scales": self.scales.tolist(),
            "weights": self.weights.tolist(),
        }


TOY_NAMES = ("ring", "gaussian", "imbalanced", "moons", "wavy")


def toy_target(name):
    if name == "ring":
        return GaussianMixture()
    if name == "gaussian":
        angle = .65
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        return Gaussian(mean=(.5, -.25), covariance=rotation@np.diag([.3**2, 1.8**2])@rotation.T)
    if name == "imbalanced":
        return GaussianMixture(centers=[[-1.8, -.6], [1.7, -.8], [.8, 1.8]],
                               scales=.3, weights=[.75, .2, .05])
    if name == "moons":
        theta = np.linspace(0, np.pi, 16)
        upper = np.c_[1.25*np.cos(theta)-.5, 1.25*np.sin(theta)-.35]
        lower = np.c_[.5-1.25*np.cos(theta), .35-1.25*np.sin(theta)]
        return GaussianMixture(centers=np.r_[upper, lower], scales=.18)
    if name == "wavy":
        return WavyGaussian()
    raise ValueError(f"Unknown toy target: {name}.")
