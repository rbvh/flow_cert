import jax
import jax.numpy as jnp

from flow_cert.cross_section.constants import Z_MASS

def make_jet(r, pt2_max, pt2_min, y_cut):
    log_weight = 0
    
    # Pt2 - Samples from 1/pt2**2
    r_pt = jnp.clip(r[0], 1e-12, 1-1e-12)
    pt2 = pt2_max*pt2_min / ((1 - r_pt) * pt2_max + r_pt * pt2_min)
    pt = jnp.sqrt(pt2)
    log_weight += jnp.log(((pt2_max - pt2_min) * pt2**2) / (pt2_max * pt2_min))
    
    # Rapidity
    r_y = r[1]
    y = (2*r_y - 1) * y_cut
    log_weight += jnp.log(2*y_cut)
    
    # Azimuth
    r_phi = r[2]
    phi = 2 * jnp.pi * r_phi
     
    four_vec = jnp.array([
        pt * jnp.cosh(y),
        pt * jnp.cos(phi),
        pt * jnp.sin(phi),
        pt * jnp.sinh(y),
    ])
    
    return four_vec, log_weight

def map_phase_space(r, sqrt_s=13000.0, mv=Z_MASS, pt_cut=30.0, y_cut=6.0):
    assert (r.shape[0] - 1) % 3 == 0
    
    n_jets = (r.shape[0] - 1) // 3
    pt2_max = (sqrt_s / 2)**2 - mv**2
    pt2_cut = pt_cut**2

    log_weight = jnp.log(2*jnp.pi) - jnp.log(sqrt_s**2)
    log_weight -= n_jets * jnp.log(16. * jnp.pi**2)

    r_jets = r[:-1].reshape((n_jets, 3))
    r_v = r[-1]
    
    # Generate the jets
    jets, weights = jax.vmap(make_jet, in_axes=(0, None, None, None))(r_jets, pt2_max, pt2_cut, y_cut)
    log_weight += jnp.sum(weights)

    # Generate the vector boson
    ptv_x = -jnp.sum(jets[:, 1])
    ptv_y = -jnp.sum(jets[:, 2])
    ptv = jnp.sqrt(ptv_x**2 + ptv_y**2)
    mtv = jnp.sqrt(ptv**2 + mv**2)
    
    yv = (2*r_v - 1) * y_cut
    log_weight += jnp.log(2 * y_cut)

    pv = jnp.array([
        mtv * jnp.cosh(yv),
        ptv_x,
        ptv_y,
        mtv * jnp.sinh(yv),
    ])
    
    e_sum = jnp.sum(jets[:, 0]) + pv[0]
    pz_sum = jnp.sum(jets[:, 3]) + pv[3]
    
    xa = (e_sum + pz_sum) / sqrt_s
    xb = (e_sum - pz_sum) / sqrt_s

    pa = jnp.array([xa*sqrt_s/2, 0, 0, xa*sqrt_s/2])
    pb = jnp.array([xb*sqrt_s/2, 0, 0, -xb*sqrt_s/2])

    weight = jnp.where((xa > 0) & (xa < 1) & (xb > 0) & (xb < 1), jnp.exp(log_weight), 0.0)

    return pa, pb, pv, jets, weight
