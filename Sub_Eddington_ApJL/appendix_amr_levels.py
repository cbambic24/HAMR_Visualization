"""Appendix poloidal slices of full-resolution dump 1980 with the theta refinement levels outlined: rho, T_i, sigma
(top, with an inset of the inner 10 Rg) and Q_theta, Q_phi, P_mag / (P_rad + P_gas) (bottom).
"""
import os
import sys
import argparse
import numpy as np
file_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(file_dir, '..', 'Analyze_HAMR_Data'))
import compute_variables as cv

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.style as style
from matplotlib.ticker import LogFormatterMathtext
import cmasher as cmr
style.use('default')
matplotlib.rcParams['text.usetex'] = True
import figs

FS = 28
plt.rcParams['xtick.labelsize'] = FS
plt.rcParams['ytick.labelsize'] = FS

# Level boundary k - 0.5 (into level k) drawn with STYLES[max_level - k]: the finest level is solid
STYLES = ['solid', 'dashed', 'dashdot', 'dotted', (0, (1, 4)), (0, (5, 8))]

def main(**kwargs):
    sim      = kwargs.get('sim')
    file_num = kwargs.get('file_num')
    lowres   = kwargs.get('lowres')
    x_max    = kwargs.get('x_max')
    z_max    = kwargs.get('z_max')
    height   = kwargs.get('height')
    dpi      = kwargs.get('dpi')
    save_dir = kwargs.get('save_dir')

    D = read_slices(sim, file_num, lowres, x_max, z_max)
    max_lev     = D['max_lev2']
    lev_bounds  = [k - 0.5 for k in range(1, max_lev + 1)]
    lev_styles  = [STYLES[max_lev - k] for k in range(1, max_lev + 1)]
    grid_args   = {'r' : D['r'], 'theta' : D['theta'], 'phi' : D['phi']}
    level_args  = {'levels' : lev_bounds, 'linewidths' : 1.5, 'linestyles' : lev_styles, 'zorder' : 2}

    panels = [
        ('rho',   r'$\rho \: (\rm{g/cm}^3)$',                    cmr.torch,          [1.e-10, 1.e-4]),
        ('Ti',    r'$T_i \: (\rm{K})$',                          cmr.prinsenvlag_r,  [5.e5, 5.e11]),
        ('sigma', r'$\sigma$',                                   cmr.prinsenvlag,    [1.e-2, 1.e2]),
        ('Q2',    r'$Q_\theta$',                                 cmr.prinsenvlag,    [1.e-1, 1.e3]),
        ('Q3',    r'$Q_\phi$',                                   cmr.prinsenvlag,    [2.e-1, 2.e3]),
        ('beta',  r'$P_{\rm mag}/(P_{\rm rad} + P_{\rm gas})$',  cmr.prinsenvlag,    [1.e-3, 1.e3])
    ]

    Cart = figs.Cartesian({})
    fig, axes = plt.subplots(2, 3, figsize=[32.0, height])
    for n, (key, label, cmap, lim) in enumerate(panels):
        ax = axes.flat[n]
        plt_args = {
            'cmap'     : cmap,
            'FS'       : FS,
            'lim'      : lim,
            'log'      : True,
            'fix_pole' : 'constant'
        }
        X = {s : D[f'X_{s}'].copy()   for s in 'lr'}
        Z = {s : D[f'Z_{s}'].copy()   for s in 'lr'}
        Q = {s : D[f'{key}_{s}'].copy() for s in 'lr'}
        im, cax = Cart.plot_xz(fig, ax, X, Z, Q, extend=cv.check_extend(Q['r'], lim), **grid_args, **plt_args)
        for s in im:
            im[s].set_rasterized(True)
        if key == 'Q3':
            cax.set_yticks([1., 10., 100., 1000.])
            cax.yaxis.set_major_formatter(LogFormatterMathtext())

        # Theta refinement levels: white over rho, T_i, sigma; black over the bottom row
        color = 'w' if n < 3 else 'k'
        for s in 'lr':
            ax.contour(D[f'X_{s}'], D[f'Z_{s}'], D[f'lev2_{s}'], colors=color, **level_args)
        if n < 3:
            plot_inset(fig, ax, Cart, D, key, grid_args, plt_args, level_args)

        ax.set_xlim([-x_max, x_max])
        ax.set_ylim([-z_max, z_max])
        ax.set_aspect('equal')
        ax.set_xlabel(r'$x \: (R_g)$', fontsize=FS)
        if n % 3 == 0:
            ax.set_ylabel(r'$z \: (R_g)$', fontsize=FS)
        ax.text(0.97, 0.88, label, fontsize=FS + 4, transform=ax.transAxes, ha='right', va='center',
                color='white', bbox=dict(facecolor='black', alpha=0.4, edgecolor='none'), zorder=4)
        ax.add_patch(patches.Circle((0, 0), D['Rin'], color='k', zorder=3))

    fig.tight_layout()
    out = f'{save_dir}/LowMdot_Appendix_Poloidal_{file_num}'
    fig.savefig(f'{out}.png', dpi=dpi)
    fig.savefig(f'{out}.pdf', dpi=dpi)
    print(f'Saved {out}.png/.pdf', flush=True)

def read_slices(sim, file_num, lowres, x_max, z_max):
    """
    Poloidal planes at phi index 0 (right, x > 0) and nphi/2 (left, x < 0)
    of a full-resolution dump, with the AMR levels (resolution=1).
    """
    data_dir  = cv.get_data_dir(sim, reduced=False, shared=False)
    read_args = {
        'cgs_grid'   : True,
        'cgs_data'   : True,
        'coords1D'   : True,
        'MBH'        : 10.0,
        'lowres1'    : lowres,
        'lowres2'    : lowres,
        'lowres3'    : lowres,
        'r_max'      : np.sqrt(x_max**2 + z_max**2) + 1.,
        'resolution' : 1,
        'k_min'      : 0,
        'k_max'      : 1
    }
    PS_r = cv.Phi_Slice(data_dir, file_num, **read_args)
    X, Z = PS_r.calc_XZ(0)
    ipi  = int(PS_r.nphi / 2)
    PS_l = cv.Phi_Slice(data_dir, file_num, **dict(read_args, k_min=ipi, k_max=ipi + 1))

    D = {}
    for side, PS in (('r', PS_r), ('l', PS_l)):
        Q = PS.calc_Q(0)
        D[f'rho_{side}']   = PS.calc_rho(0)
        D[f'Ti_{side}']    = PS.calc_Ti(0)
        D[f'sigma_{side}'] = PS.calc_sigma(0)
        D[f'Q2_{side}']    = np.abs(Q[2])
        D[f'Q3_{side}']    = np.abs(Q[3])
        D[f'beta_{side}']  = PS.calc_pmag_pradgas(0)
        D[f'lev2_{side}']  = PS.get_vars2D(['level_x2'], 0).astype(float)
        D[f'X_{side}']     = X[side]
        D[f'Z_{side}']     = Z[side]
    D['r']        = PS_r.r
    D['theta']    = PS_r.th
    D['phi']      = PS_r.phi
    D['Rin']      = float(PS_r.H.params['Rin'])
    D['max_lev2'] = int(PS_r.H.amr['max_levelx2'])
    print(f"dump {file_num}: t = {float(PS_r.H.params['t']):.2f}", flush=True)
    return D

def plot_inset(fig, ax, Cart, D, key, grid_args, plt_args, level_args):
    """Inset of the x < 0 half, x in [-10, 0] and |z| < 2.5 Rg, with the level outlines."""
    axi = ax.inset_axes([0.005, 0.01, 0.40, 0.36])
    X   = {s : D[f'X_{s}'].copy()   for s in 'lr'}
    Z   = {s : D[f'Z_{s}'].copy()   for s in 'lr'}
    Q   = {s : D[f'{key}_{s}'].copy() for s in 'lr'}
    im, _ = Cart.plot_xz(fig, axi, X, Z, Q, nocbar=True, **grid_args, **plt_args)
    for s in im:
        im[s].set_rasterized(True)
    axi.contour(D['X_l'], D['Z_l'], D['lev2_l'], colors='w', **level_args)
    axi.add_patch(patches.Circle((0, 0), D['Rin'], color='k', zorder=3))
    axi.set_xlim([-10., 0.])
    axi.set_ylim([-2.5, 2.5])
    axi.set_aspect('equal', anchor='SW')
    axi.tick_params(colors='w', direction='in', length=8, width=1.5, labelbottom=False, labelleft=False)
    axi.set_xticks([-10, -5])
    axi.set_yticks([-2, 0, 2])
    for spine in axi.spines.values():
        spine.set_edgecolor('w')
        spine.set_linewidth(2.)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
                        description="""Appendix poloidal slices with the theta refinement levels.""")
    parser.add_argument('--sim', type=str, required=False, default='Transition_XRB_LowMdot_SANE_HiRes',
                        help = """simulation""")
    parser.add_argument('--file_num', type=int, required=False, default=1980,
                        help = """full-resolution dump""")
    parser.add_argument('--lowres', type=int, required=False, default=1,
                        help = """downsampling of the read in all three directions""")
    parser.add_argument('--x_max', type=float, required=False, default=25.,
                        help = """panel half-width in Rg""")
    parser.add_argument('--z_max', type=float, required=False, default=17.,
                        help = """panel half-height in Rg""")
    parser.add_argument('--height', type=float, required=False, default=13.,
                        help = """figure height in inches (width 32)""")
    parser.add_argument('--dpi', type=int, required=False, default=300,
                        help = """dpi of the saved figure""")
    parser.add_argument('--save_dir', type=str, required=False, default=f'{cv.user_path}/PDF',
                        help = """output directory""")
    args = parser.parse_args()
    main(**vars(args))
