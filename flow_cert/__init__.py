"""Flow matching and discrete change-of-variables densities."""
import jax

# Spatial bounds and discrete densities use float64.
jax.config.update("jax_enable_x64", True)
