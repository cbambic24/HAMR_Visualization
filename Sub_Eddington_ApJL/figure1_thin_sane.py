"""
Figure 1 of the Sub-Eddington ApJL, made in one step: the 3D density volume
render with field lines on the left, and poloidal slices of density, ion
temperature and electron temperature on the right, each with its own colorbar.

The figure layout is fixed first, and the render is ray cast with exactly one
ray per output pixel of its panel (no resampling); the field lines are drawn
as vectors at the output dpi, occluded by the gas in front of them.

The ray caster, the cache loader and the field-line drawing are those of
render_volume_density.py (same folder). The poloidal slices are read from the
dump with the H-AMR toolkit (compute_variables.Phi_Slice).

Figure 1 command (the cache directory holds the lowres-1 log-density cache;
the field lines are the npz files written by the field-line tracer):

    python figure1_thin_sane.py --sim Transition_XRB_LowMdot_SANE_HiRes \
        --file_num 1980 --lowres 1 \
        --cache_dir <cache>/1980_lowres1_r55_phi_major --radius 55 \
        --azimuth 125 --elevation 20 --view_radius 36 --view_aspect 1.35 \
        --fieldlines Fieldlines_1980_north_lowres2.npz Fieldlines_1980_south_lowres2.npz \
        --phi0 215 --axis_label R --output <out>.png

With azimuth 125 the render's right side shows phi = 215 deg, the plane of the
poloidal cut (phi0 = 215 on the right, 35 on the left).
"""

import sys
import os
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
file_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{file_dir}')
asys_path = os.path.join(file_dir, '..', 'Analyze_HAMR_Data')
sys.path.insert(0, f'{asys_path}')
import render_volume_density as rvd
import compute_variables as cv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['text.usetex'] = True
import matplotlib.patches as patches
from matplotlib.colors import LogNorm
import matplotlib.cm as mcm
import cmasher as cmr # colormaps I like
import figs

W  = 7.1     # ApJ two-column (full page) width, inches
FS = 8

def main(**kwargs):
    sim             = kwargs.get('sim')
    file_num        = kwargs.get('file_num')
    lowres          = kwargs.get('lowres')
    reduced         = kwargs.get('reduced')
    shared          = kwargs.get('shared')
    cache_dir       = kwargs.get('cache_dir')
    radius          = kwargs.get('radius')
    azimuth         = kwargs.get('azimuth')
    elevation       = kwargs.get('elevation')
    view_radius     = kwargs.get('view_radius')
    view_aspect     = kwargs.get('view_aspect')
    opacity_lim     = kwargs.get('opacity_lim')
    opacity_power   = kwargs.get('opacity_power')
    opacity_scale   = kwargs.get('opacity_scale')
    fieldlines      = kwargs.get('fieldlines')
    fieldline_width = kwargs.get('fieldline_width')
    depth_bins      = kwargs.get('depth_bins')
    x_max           = kwargs.get('x_max')
    y_max           = kwargs.get('y_max')
    Wr              = kwargs.get('stack_width')
    rho_lim         = kwargs.get('rho_lim')
    rho3d_lim       = kwargs.get('rho3d_lim')
    Ti_lim          = kwargs.get('Ti_lim')
    Te_lim          = kwargs.get('Te_lim')
    phi0            = kwargs.get('phi0')
    axis_lab        = kwargs.get('axis_label')
    output          = kwargs.get('output')
    dpi             = kwargs.get('dpi')

    plt.rcParams.update({'font.family' : 'serif', 'font.size' : FS, 'xtick.labelsize' : FS - 1,
                         'ytick.labelsize' : FS - 1, 'axes.linewidth' : 0.6})

    # Layout in inches: the stack sets the height, the render keeps its aspect ratio
    gap, m_b, m_t = 0.06, 0.36, 0.08
    h   = Wr * (2. * y_max) / (2. * x_max)
    Hs  = 3. * h + 2. * gap

    # One ray per output pixel: the render panel is a whole number of pixels
    # wide and high, and its vertical extent keeps the rays square
    pixels_y = int(round(Hs * dpi))
    pixels_x = int(round(Hs * view_aspect * dpi))
    Hs       = pixels_y / dpi
    Wl       = pixels_x / dpi
    edge_x   = view_radius
    edge_y   = view_radius * pixels_y / pixels_x

    H   = round((Hs + m_b + m_t) * dpi) / dpi   # whole pixels, so the panel is not shifted
    x0  = 0.47                       # render
    xcb = x0 + Wl + 0.06             # render colorbar
    xr  = xcb + 0.07 + 0.71          # stack
    xc  = xr + Wr + 0.05             # stack colorbars
    print(f'Figure {W:.2f} x {H:.2f} in: render {Wl:.2f} x {Hs:.2f} in, '
          f'poloidal panels {Wr:.2f} x {h:.2f} in, right edge {xc + 0.07 + 0.28:.2f} in', flush=True)
    frac = lambda x, y, w, hh: [x / W, y / H, w / W, hh / H]

    print(f'Render: {pixels_x} x {pixels_y} rays over '
          f'[{-edge_x:.2f}, {edge_x:.2f}] x [{-edge_y:.2f}, {edge_y:.2f}] Rg', flush=True)

    # Native-spherical log-density cache (must already exist)
    cache_options = SimpleNamespace(
        cache_dir    = Path(cache_dir),
        simulation   = sim,
        dump         = file_num,
        lowres       = lowres,
        full         = not reduced,
        data_dir     = None,
        radius       = radius,
        phi_batch    = None,
        cache_layout = 'phi-major',
        reuse_cache  = True,
        ds_smooth    = None
    )
    log_density, meta = rvd.load_fields(cache_options)

    # Ray cast: colormap over rho3d_lim, opacity over opacity_lim
    color_min,   color_max   = np.log10(rho3d_lim)
    opacity_min, opacity_max = np.log10(opacity_lim)
    color_table = cmr.torch(np.linspace(0, 1, 4096))[:, :3].astype(np.float32)
    depth_T     = np.ones((pixels_y, pixels_x, depth_bins), np.float32) if fieldlines else None
    image, alpha, failures, segments = rvd.raycast(
        log_density,
        np.array(meta['origin']),
        np.array(meta['delta']),
        np.array(meta['offset']),
        radius,
        meta['rh'],
        color_table,
        pixels_y,
        pixels_x,
        azimuth,
        elevation,
        edge_x,
        edge_y,
        color_min,
        color_max,
        opacity_min,
        opacity_max,
        opacity_power,
        opacity_scale,
        0,                           # nearest sampling
        depth_T
    )
    print('TRAVERSAL', failures, segments, flush=True)
    if failures:
        raise RuntimeError('ray traversal failed')
    del log_density

    # Poloidal slices: right half at phi0, left half at phi0 + pi (cylindrical R)
    MBH = 10.0
    data_dir = cv.get_data_dir(sim, reduced, shared)
    read_args_r = {
        'cgs_grid' : True,
        'cgs_data' : True,
        'coords1D' : True,
        'MBH'      : MBH,
        'lowres1'  : lowres,
        'lowres2'  : lowres,
        'lowres3'  : 1,          # only the two phi slices are read
        'r_max'    : 1.05 * np.sqrt(x_max * x_max + y_max * y_max),
        'k_min'    : 0,
        'k_max'    : 1
    }
    Hd = cv.hr.Read(data_dir)
    Hd.read_params(file_num)
    nphi = int(Hd.params['nb3'] * Hd.params['bs3'] * Hd.upscalex3)
    k0   = int(round(phi0 / 360. * nphi)) % nphi
    kpi  = (k0 + nphi // 2) % nphi
    read_args_r['k_min'], read_args_r['k_max'] = k0, k0 + 1
    read_args_l = read_args_r.copy()
    read_args_l['k_min'], read_args_l['k_max'] = kpi, kpi + 1
    PS_r = cv.Phi_Slice(data_dir, file_num, **read_args_r)
    PS_l = cv.Phi_Slice(data_dir, file_num, **read_args_l)
    X, Z = PS_r.calc_RZ(0)
    print(f'poloidal cut: phi = {360. * k0 / nphi:.2f} deg (right, k = {k0}) and '
          f'{360. * kpi / nphi:.2f} deg (left, k = {kpi}) of nphi = {nphi}', flush=True)
    quantities = [
        {'r' : PS_r.calc_rho(0), 'l' : PS_l.calc_rho(0)},
        {'r' : PS_r.calc_Ti(0),  'l' : PS_l.calc_Ti(0)},
        {'r' : PS_r.calc_Te(0),  'l' : PS_l.calc_Te(0)}
    ]
    cmaps  = [cmr.torch, cmr.prinsenvlag_r, cmr.prinsenvlag_r]
    lims   = [rho_lim, Ti_lim, Te_lim]
    labels = [r'$\rho \: (\rm{g/cm}^3)$', r'$T_i \: (\rm{K})$', r'$T_e \: (\rm{K})$']

    fig = plt.figure(figsize=(W, H))

    # 3D render: the ray-cast image at one ray per pixel
    ax = fig.add_axes(frac(x0, m_b, Wl, Hs))
    # (the panel box already has the image's aspect ratio, so aspect='auto' cannot resize it)
    ax.imshow(image, origin='lower', extent=[-edge_x, edge_x, -edge_y, edge_y],
              aspect='auto', interpolation='none')
    ax.set_xlim(-edge_x, edge_x)
    ax.set_ylim(-edge_y, edge_y)

    # Field lines as vectors, hidden behind the horizon and faded by the gas in front of them
    if fieldlines:
        lines, r_h = rvd.load_fieldlines(fieldlines, file_num, meta['rh'])

        def visibility(A, B, d):
            return rvd.calc_line_visibility(A, B, d, depth_T, edge_x, edge_y, radius)

        rvd.draw_fieldlines(ax, lines, r_h, azimuth, elevation, view_radius,
                            fieldline_width, visibility=visibility)
        print('FIELDLINES', len(lines), 'lines from', [str(f) for f in fieldlines], flush=True)

    ax.set_xlabel(r'$\mathrm{Projected} \: R \: (R_g)$', fontsize=FS)
    ax.set_ylabel(r'$\mathrm{Projected} \: z \: (R_g)$', fontsize=FS, labelpad=0)
    ax.tick_params(axis='y', pad=1.5)
    cax = fig.add_axes(frac(xcb, m_b, 0.07, Hs))
    cb  = fig.colorbar(mcm.ScalarMappable(norm=LogNorm(*rho3d_lim), cmap=cmr.torch), cax=cax,
                       extend='both')
    cb.minorticks_off()
    cb.ax.tick_params(labelsize=FS - 2, pad=1.5)

    # Poloidal stack: density, ion temperature, electron temperature
    Cart = figs.Cartesian(PS_r.H.params)
    for i, (D, cmap, lim, label) in enumerate(zip(quantities, cmaps, lims, labels)):
        y = m_b + (2 - i) * (h + gap)
        a = fig.add_axes(frac(xr, y, Wr, h))
        plt_args = {
            'lim'      : lim,
            'log'      : True,
            'fix_pole' : 'constant',
            'nocbar'   : True
        }
        im, _ = Cart.plot_xz(fig, a, X, Z, D, cmap, FS, r=PS_r.r, theta=PS_r.th, phi=PS_r.phi,
                             **plt_args)
        a.set_aspect('equal')
        a.set_xlim([-x_max, x_max])
        a.set_ylim([-y_max, y_max])
        a.add_patch(patches.Circle((0, 0), PS_r.H.params['Rin'], color='k', zorder=3))
        a.set_ylabel(r'$z \: (R_g)$', fontsize=FS, labelpad=-1)
        a.tick_params(axis='y', pad=1.5)
        if i < 2:
            a.set_xticklabels([])
        else:
            a.set_xlabel(rf'${axis_lab} \: (R_g)$', fontsize=FS)
        a.text(0.03, 0.86, label, transform=a.transAxes, ha='left', va='center', color='white',
               fontsize=FS - 1, bbox=dict(facecolor='black', alpha=0.4, edgecolor='none', pad=1.5))
        c  = fig.add_axes(frac(xc, y, 0.06, h))
        cb = fig.colorbar(im['r'], cax=c, extend=cv.check_extend(D['r'], lim))
        cb.minorticks_off()
        cb.ax.tick_params(labelsize=FS - 2)

    print(f"t = {PS_r.H.params['t']:.1f} Rg/c", flush=True)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    fig.savefig(output, dpi=dpi)
    print(f'Saved {output}', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
                        description="""Figure 1: 3D density render + density,
                        Ti, Te poloidal stack, composed in one step.""")

    # Data
    parser.add_argument('--sim', type=str, required=False,
                        default='Transition_XRB_LowMdot_SANE_HiRes',
                        help = """simulation (data) name""")
    parser.add_argument('--file_num', type=int, required=False, default=1980,
                        help = """dump number""")
    parser.add_argument('--lowres', type=int, required=False, default=1,
                        help = """downsampling of the poloidal slices in r and
                        theta, and of the render cache in r, theta and phi""")
    parser.add_argument('--reduced', action=argparse.BooleanOptionalAction,
                        default=False,
                        help = """reduced dumps (default: False)""")
    parser.add_argument('--shared', action=argparse.BooleanOptionalAction,
                        default=False,
                        help = """data in proj-shared (default: False, i.e.
                        cbambic/DATA)""")

    # 3D render
    parser.add_argument('--cache_dir', type=str, required=True,
                        help = """directory of the native-spherical
                        log-density cache (render_volume_density.py)""")
    parser.add_argument('--radius', type=float, required=False, default=55.,
                        help = """outer radius of the rendered data in Rg""")
    parser.add_argument('--azimuth', type=float, required=False, default=125.,
                        help = """azimuth of the viewer in deg""")
    parser.add_argument('--elevation', type=float, required=False, default=20.,
                        help = """elevation of the viewer above the midplane
                        in deg""")
    parser.add_argument('--view_radius', type=float, required=False, default=36.,
                        help = """horizontal half-width of the render in Rg""")
    parser.add_argument('--view_aspect', type=float, required=False, default=1.35,
                        help = """width:height of the render panel""")
    parser.add_argument('--rho3d_lim', type=float, nargs=2, required=False,
                        default=[1.e-13, 1.e-5],
                        help = """density limits of the render colormap
                        (g/cm^3)""")
    parser.add_argument('--opacity_lim', type=float, nargs=2, required=False,
                        default=[1.e-13, 1.e-5],
                        help = """density limits of the render opacity mapping
                        (g/cm^3)""")
    parser.add_argument('--opacity_power', type=float, required=False, default=16.,
                        help = """power of the render opacity mapping""")
    parser.add_argument('--opacity_scale', type=float, required=False, default=4.,
                        help = """extinction per Rg at the upper opacity
                        limit""")
    parser.add_argument('--fieldlines', type=str, nargs='+', required=False,
                        default=None,
                        help = """field-line npz files of the field-line
                        tracer""")
    parser.add_argument('--fieldline_width', type=float, required=False,
                        default=0.64,
                        help = """line width of the field lines in pt
                        (default 0.64, as they appeared in the earlier
                        two-step Figure 1)""")
    parser.add_argument('--depth_bins', type=int, required=False, default=256,
                        help = """depth samples per pixel of the transmission
                        table that occludes the field lines""")

    # Poloidal stack
    parser.add_argument('--x_max', type=float, required=False, default=20.,
                        help = """half-width of the poloidal panels in Rg""")
    parser.add_argument('--y_max', type=float, required=False, default=11.,
                        help = """half-height of the poloidal panels in Rg""")
    parser.add_argument('--stack_width', type=float, required=False, default=1.6,
                        help = """width of the poloidal panels in inches""")
    parser.add_argument('--rho_lim', type=float, nargs=2, required=False,
                        default=[1.e-10, 1.e-4],
                        help = """poloidal density limits (g/cm^3)""")
    parser.add_argument('--Ti_lim', type=float, nargs=2, required=False,
                        default=[5.e5, 5.e11],
                        help = """ion temperature limits (K)""")
    parser.add_argument('--Te_lim', type=float, nargs=2, required=False,
                        default=[5.e5, 5.e11],
                        help = """electron temperature limits (K)""")
    parser.add_argument('--phi0', type=float, required=False, default=215.,
                        help = """azimuth (deg) of the right half of the
                        poloidal cut; the left half is phi0 + 180""")
    parser.add_argument('--axis_label', type=str, required=False, default='R',
                        help = """horizontal axis name of the poloidal
                        panels""")

    # Output
    parser.add_argument('--output', type=str, required=True,
                        help = """output image""")
    parser.add_argument('--dpi', type=int, required=False, default=600,
                        help = """output dpi""")
    args = parser.parse_args()
    main(**vars(args))
