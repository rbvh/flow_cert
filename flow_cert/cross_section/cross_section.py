"""u ubar -> Z + 0..5 gluons, summed over both beam assignments."""
from pathlib import Path

import jax
import jax.numpy as jnp

from flow_cert.cross_section.alphas import load_alphas
from flow_cert.cross_section.constants import Z_MASS
from flow_cert.cross_section.pdf import load_pdfs
from flow_cert.cross_section.phase_space import map_phase_space
from flow_cert.cross_section.v_jets.model.parameters import calculate_full_parameters
from flow_cert.cross_section.v_jets.processes import all_processes_jaxified as processes


def build_cross_section(n_jets=1, sqrt_s=13000., pt_cut=20., y_cut=5., deltar_cut=.4):
    process = getattr(processes, f"smatrix_Matrix_{2*n_jets+2}_uux_z{'g'*n_jets}")
    data = str(Path(__file__).resolve().parent/"lhapdf")
    alphas, pdfs = load_alphas(data), load_pdfs(data)
    params = calculate_full_parameters({("mass", 23): Z_MASS, ("sminputs", 3): 1.})

    def cross_section(r):
        pa, pb, pv, jets, weight_ps = map_phase_space(r, sqrt_s, Z_MASS, pt_cut, y_cut)
        passed = weight_ps > 0.
        if n_jets >= 2:
            y = .5*jnp.log((jets[:, 0]+jets[:, 3])/(jets[:, 0]-jets[:, 3]))
            phi = jnp.arctan2(jets[:, 2], jets[:, 1])
            dphi = (phi[:, None]-phi[None, :]+jnp.pi) % (2*jnp.pi)-jnp.pi
            dr2 = (y[:, None]-y[None, :])**2+dphi**2
            passed &= ~jnp.any(jnp.triu(dr2 < deltar_cut**2, k=1))

        def evaluate(_):
            scale = (jnp.sqrt(pv[1]**2+pv[2]**2+Z_MASS**2)
                     +jnp.sqrt(jets[:, 1]**2+jets[:, 2]**2).sum())/2
            xa, xb = 2*pa[0]/sqrt_s, 2*pb[0]/sqrt_s
            fa, fb = pdfs(xa, scale)/xa, pdfs(xb, scale)/xb
            me1 = process(jnp.vstack((pa, pb, pv, jets)), params)
            me2 = process(jnp.vstack((pb, pa, pv, jets)), params)
            flux = 1/(2*xa*xb*sqrt_s**2)
            return jnp.maximum(weight_ps*alphas(scale)**n_jets*flux*.389379338e9
                               *(me1*fa[7]*fb[3]+me2*fa[3]*fb[7]), 0.)

        return jax.lax.cond(passed, evaluate, lambda _: jnp.asarray(0.), None)
    return cross_section, 3*n_jets+1
