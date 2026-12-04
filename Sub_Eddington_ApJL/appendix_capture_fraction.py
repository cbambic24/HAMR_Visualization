"""Appendix capture fraction of the thin SANE: chi_capt(r, theta) from Capture_Fraction (captured_radiation.py), the
radiative emission with the radiation-flux streamlines, and the same with the captured region (chi_capt >= chi_cut)
removed.
"""
import os
import sys
import argparse
import numpy as np
file_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(file_dir, '..', 'Analyze_HAMR_Data'))
import compute_variables as cv
import hamr_read as hr
import theory as theory

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.style as style
from matplotlib.colors import Normalize, LogNorm
import cmasher as cmr
matplotlib.rcParams['text.usetex'] = True
style.use('seaborn-v0_8-bright')
matplotlib.rcParams['figure.dpi']  = 300
import figs

# Figure layout (inches): 3150 x 1028 px at 300 dpi
W, H      = 3150 / 300., 1028 / 300.
FS        = 12
YLAB      = 0.55       # room left of each panel for its y label
CB_W      = 0.075      # colourbar width
CB_PAD    = 0.05       # gap between a panel and its colourbar
CB_LABELS = 0.55       # room right of a colourbar for its tick labels
LEFT      = 0.05
BOTTOM    = 0.52
TOP       = 0.08
MIN_GAP   = 0.08
plt.rcParams['xtick.labelsize'] = FS
plt.rcParams['ytick.labelsize'] = FS

# Emission colour map: upper half of prinsenvlag, white -> blue
QRAD_CMAP = cmr.get_sub_cmap('cmr.prinsenvlag', 0.5, 1.0)
QLABEL    = r'$\langle G_t \rangle_{\varphi} \: (L_{\rm Edd}/R_g^3)$'

def main(**kwargs):
    sim       = kwargs.get('sim')
    file_num  = kwargs.get('file_num')
    R_max     = kwargs.get('R_max')
    z_max     = kwargs.get('z_max')
    qlim      = kwargs.get('qlim')
    chi_cut   = kwargs.get('chi_cut')
    npts      = kwargs.get('npts')
    dens      = kwargs.get('dens')
    lw        = kwargs.get('lw')
    arrowsize = kwargs.get('arrowsize')
    MBH       = kwargs.get('MBH')
    save_dir  = kwargs.get('save_dir')

    Theory = theory.Analytic(hr.CONSTANTS, cgs=True)
    c      = hr.CONSTANTS['c']
    Rg     = hr.CONSTANTS['G'] * MBH * hr.CONSTANTS['Msun'] / (c * c)
    L_Edd  = Theory.calc_LEdd(MBH=MBH)

    base = f'{cv.user_path}/Averages/{sim}/Reduced_Resolution'
    with np.load(f'{base}/Capture_Fraction/Capture_Fraction_{file_num}.npz') as z:
        r     = z['r'].astype(np.float64)
        theta = z['theta'].astype(np.float64)
        chi   = z['chi'].astype(np.float64)
    with np.load(f'{base}/Heating_Slices/Heating_Slices_{file_num}.npz') as z:
        Q = z['qrad'].astype(np.float64) / z['Vol'].astype(np.float64) * Rg * Rg * Rg / L_Edd
        a = float(np.ravel(z['a'])[0])
    with np.load(f'{base}/Slices/Slices_{file_num}.npz') as z:
        Vol = z['Vol'].astype(np.float64)
        F_R = -z['R_tR'].astype(np.float64) / Vol
        F_z = -z['R_tz'].astype(np.float64) / Vol
    # Cells with no emission (<= 0) are drawn below the colour range
    Q[Q <= 0.] = 1.e-13
    rH = Theory.calc_R_Horizon(a)

    # Plotted region
    i_max = int(np.searchsorted(r, np.hypot(R_max, z_max) * 1.05)) + 1
    R     = r[:i_max, None] * np.sin(theta)[None, :]
    Z     = r[:i_max, None] * np.cos(theta)[None, :]
    chi   = chi[:i_max]
    Q     = Q[:i_max]
    F_R   = F_R[:i_max]
    F_z   = F_z[:i_max]

    # Streamlines on a uniform npts x npts (R, z) grid interpolated from the (r, theta) data
    R_uni, Z_uni = np.meshgrid(np.linspace(0., R_max, npts), np.linspace(-z_max, z_max, npts))
    vec_args = {
        'dens'               : dens,
        'linewidth'          : lw,
        'color'              : 'black',
        'broken_streamlines' : True,
        'arrowsize'          : arrowsize,
        'cross_pole'         : False
    }

    # Captured cells (chi >= chi_cut) are set below the colour range in the right panel, drawn white
    Q_esc = np.where(chi >= chi_cut, 1.e-13, Q)
    chi_contour = {
        'quantities' : [chi],
        'levels'     : [chi_cut],
        'linewidths' : [1.0],
        'colors'     : ['k']
    }
    panels = [
        (chi,   r'$\chi_{\rm capt}$', cmr.prinsenvlag_r, {'lim' : [0., 1.], 'log' : False}),
        (Q,     QLABEL,               QRAD_CMAP,         {'lim' : qlim,     'log' : True}),
        (Q_esc, QLABEL,               QRAD_CMAP,         {'lim' : qlim,     'log' : True, 'contours' : chi_contour})
    ]
    cbars = [
        (Normalize(0., 1.), cmr.prinsenvlag_r, [0., 0.25, 0.5, 0.75, 1.], 'neither'),
        (LogNorm(*qlim),    QRAD_CMAP,         q_ticks(qlim),             'both'),
        (LogNorm(*qlim),    QRAD_CMAP,         q_ticks(qlim),             'both')
    ]

    Cart  = figs.Cartesian([])
    fig   = plt.figure(figsize=[W, H])
    boxes = panel_boxes(R_max, z_max)
    for i, ((D, label, cmap, plt_args), (norm, cb_cmap, ticks, extend)) in enumerate(zip(panels, cbars)):
        ax = fig.add_axes(boxes[i])
        im, _ = Cart.plot_Rz(fig, ax, {'r' : R}, {'r' : Z}, {'r' : D}, cmap, FS, nocbar=True, **plt_args)
        im['r'].set_rasterized(True)
        if i > 0:
            Cart.plot_Rz_vec(fig, ax, {'r' : R}, {'r' : Z}, R_uni, Z_uni, {'r' : F_R}, {'r' : F_z}, **vec_args)
        frame(ax, rH, R_max, z_max, label)
        ax.set_position(boxes[i])
        right_colorbar(fig, ax, norm, cb_cmap, ticks, extend=extend)
    ax.text(0.94, 0.06, rf'$\chi_{{\rm capt}} < {chi_cut:g}$', fontsize=FS + 2, transform=ax.transAxes,
            va='bottom', **box_options())

    out = f'{save_dir}/LowMdot_Capture_Appendix_Row_{file_num}.png'
    fig.savefig(out, format='png', dpi=300)
    plt.close(fig)
    print(f'Saved {out}', flush=True)

def q_ticks(qlim):
    """Every decade of the emission colour range."""
    return [10.**k for k in range(int(np.log10(qlim[0])), int(np.log10(qlim[1])) + 1)]

def panel_boxes(R_max, z_max):
    """Three equal-aspect panels of equal size, each with its y label and colourbar, evenly spaced."""
    cb_room = CB_PAD + CB_W + CB_LABELS
    h_max   = H - BOTTOM - TOP
    w_max   = (W - LEFT - 2 * MIN_GAP) / 3. - YLAB - cb_room
    h       = min(h_max, w_max * 2. * z_max / R_max)
    w       = h * R_max / (2. * z_max)
    gap     = (W - 3 * (YLAB + w + cb_room) - LEFT) / 2.
    y0      = BOTTOM + 0.5 * (h_max - h)
    boxes, x = [], LEFT
    for i in range(3):
        x += YLAB
        boxes.append([x / W, y0 / H, w / W, h / H])
        x += w + cb_room + gap
    return boxes

def box_options():
    box = dict(facecolor='black', alpha=0.45, edgecolor='0.7', boxstyle='round,pad=0.4')
    return dict(ha='right', color='white', bbox=box)

def frame(ax, rH, R_max, z_max, label):
    """Horizon, limits, axis labels and the boxed panel label."""
    ax.add_patch(patches.Circle((0, 0), rH, color='k', zorder=3))
    ax.set_xlim(0., R_max)
    ax.set_ylim(-z_max, z_max)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel(r'$R \: (R_g)$', fontsize=FS + 1)
    ax.set_ylabel(r'$z \: (R_g)$', fontsize=FS + 1, labelpad=0)
    ax.text(0.94, 0.94, label, fontsize=FS + 2, transform=ax.transAxes, va='top', **box_options())

def right_colorbar(fig, ax, norm, cmap, ticks, extend='neither'):
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + CB_PAD / W, pos.y0, CB_W / W, pos.height])
    cb  = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend=extend)
    cb.set_ticks(ticks)
    cb.minorticks_off()
    cax.tick_params(labelsize=FS, length=2.5, width=.6, pad=1.5)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
                        description="""Appendix capture fraction of the thin SANE.""")
    parser.add_argument('--sim', type=str, required=False, default='LowMdot_SANE_HiRes_Tracer',
                        help = """simulation""")
    parser.add_argument('--file_num', type=int, required=False, default=7873,
                        help = """reduced frame""")
    parser.add_argument('--R_max', type=float, required=False, default=12.,
                        help = """panel width in Rg""")
    parser.add_argument('--z_max', type=float, required=False, default=6.,
                        help = """panel half-height in Rg""")
    parser.add_argument('--qlim', type=float, nargs=2, required=False, default=[1.e-8, 1.e-3],
                        help = """emission colour limits (L_Edd/Rg^3)""")
    parser.add_argument('--chi_cut', type=float, required=False, default=0.5,
                        help = """cells with chi_capt >= chi_cut are removed in the right panel""")
    parser.add_argument('--npts', type=int, required=False, default=200,
                        help = """points per side of the streamline grid""")
    parser.add_argument('--dens', type=float, required=False, default=2.0,
                        help = """streamline density""")
    parser.add_argument('--lw', type=float, required=False, default=0.4,
                        help = """streamline width""")
    parser.add_argument('--arrowsize', type=float, required=False, default=0.5,
                        help = """streamline arrow size""")
    parser.add_argument('--MBH', type=float, required=False, default=10.,
                        help = """black hole mass in Msun""")
    parser.add_argument('--save_dir', type=str, required=False, default=f'{cv.user_path}/PDF',
                        help = """output directory""")
    args = parser.parse_args()
    main(**vars(args))
