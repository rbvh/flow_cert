"""Flow matching and discrete change-of-variables densities."""
import jax

# Flow and physics calculations use float32/complex64 throughout.
jax.config.update("jax_enable_x64", False)
jax.config.update("jax_default_matmul_precision", "highest")
