"""Figure 2: full-resolution midplane slices of dump 1980 of Transition_XRB_LowMdot_SANE_HiRes (density, T_i,
Prad/Pgas) above density-weighted phase profiles, 2-30 Rg, over reduced frames 7912-7918 (Phase_Profiles_<n>.npz):

    <q>_rho,ph(r) = sum rho q sqrt(-g) dx2 dx3 [sigma<3][phase] / sum rho sqrt(-g) dx2 dx3 [sigma<3][phase]

phases: Total, Hot (T_i > 1e8 K), Cold (T_i < 1e8 K). Numerators and masses are time-averaged (trapezoid in t),
then divided. T_rad = (3 <P_rad>_rho / a)^(1/4).
  1. density: Total, Hot, Cold
  2. temperature: T_i, T_e, T_rad; total solid, hot dashed, cold dash-dotted
  3. pressures: P_mag, P_rad, P_gas = (gam - 1) u_gas; total solid, hot dashed, cold dash-dotted
--profiles_only draws only the bottom row (no full-resolution read). --start/--end set the frame window.
"""
import argparse
import gc
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'HAMR_Visualization/Analyze_HAMR_Data'))

import compute_variables as cv
import hamr_read as hr
import figs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import cmasher as cmr
import matplotlib.style as style
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
style.use('default')
matplotlib.rcParams['text.usetex'] = True
matplotlib.rcParams['figure.dpi']  = 300

FS      = 28
TICK_FS = FS + 6       # tick labels (axes and colorbars)
YLAB_FS = FS + 4       # y-axis labels of the profile row
plt.rcParams['xtick.labelsize'] = FS
plt.rcParams['ytick.labelsize'] = FS
R_MIN, R_MAX = 2., 30.

TOTAL_COLOR     = '#33BBEE'
PHASES          = [('hot',  '#EE7733', r'$\rm{Hot}\:\rm{Phase}$'),
                   ('cold', '#0077BB', r'$\rm{Cold}\:\rm{Phase}$')]
TEMP_COLORS     = {'Ti'   : 'darkorange',
                   'Te'   : 'dodgerblue',
                   'Trad' : 'crimson'}
TEMP_LABELS     = {'Ti'   : r'$\rm{Ions}$',
                   'Te'   : r'$\rm{Electrons}$',
                   'Trad' : r'$\rm{Radiation}$'}
PRESSURE_COLORS = {'Pmag' : 'dodgerblue',
                   'Prad' : 'crimson',
                   'Pthm' : 'darkorange'}


def main(**kwargs):
    dpi           = kwargs.get('dpi')
    rho_lim       = kwargs.get('rho_lim')
    Ti_lim        = kwargs.get('Ti_lim')
    ratio_lim     = kwargs.get('ratio_lim')
    start         = kwargs.get('start')
    end           = kwargs.get('end')
    profiles_only = kwargs.get('profiles_only')

    prof = phase_profiles(start, end)
    tag  = f'1980_HR_PhaseProfiles_{start}_{end}'

    # Bottom row only (no full-resolution read)
    if profiles_only:
        fig = plt.figure(figsize=[32.0, 9.0])
        gs  = gridspec.GridSpec(1, 3, figure=fig)
        plot_profiles([fig.add_subplot(gs[0, i]) for i in range(3)], prof)
        for a in fig.axes:
            a.tick_params(which='major', labelsize=TICK_FS)
        fig.tight_layout()
        path = ROOT / f'PDF/LowMdot_Midplane_{tag}_bottom_row.png'
        fig.savefig(path, dpi=150)
        print(f'Saved {path}', flush=True)
        return

    simulation = 'Transition_XRB_LowMdot_SANE_HiRes'
    data_dir   = cv.get_data_dir(simulation, reduced=False, shared=False)
    read_args  = {
        'cgs_grid' : True,
        'cgs_data' : True,
        'coords1D' : True,
        'MBH'      : 10.0,
        'lowres1'  : 1,
        'lowres2'  : 1,
        'lowres3'  : 1,
        'r_max'    : 45.
    }
    rho_args   = {
        'cmap'     : cmr.torch,
        'FS'       : FS,
        'lim'      : rho_lim,
        'log'      : True,
        'fix_pole' : 'average'
    }
    Ti_args    = {
        'cmap'     : cmr.iceburn,
        'FS'       : FS,
        'lim'      : Ti_lim,
        'log'      : True,
        'fix_pole' : 'average'
    }
    pres_args  = {
        'cmap'     : cmr.prinsenvlag,
        'FS'       : FS,
        'lim'      : ratio_lim,
        'log'      : True,
        'fix_pole' : 'average'
    }

    # Full-resolution midplane slices of dump 1980
    print(f'Reading full-resolution dump 1980 from {data_dir}', flush=True)
    MS            = cv.Midplane_Slice(data_dir, 1980, **read_args)
    X, Y          = MS.calc_XY()
    rho           = {'r' : MS.calc_rho()}
    Ti            = {'r' : MS.calc_Ti()}
    prad_pgas     = {'r' : MS.calc_prad_pgas()}
    params        = dict(MS.H.params)
    r, theta, phi = MS.r, MS.th, MS.phi
    print(f't={params["t"]}, density_scale={params["density_scale"]}', flush=True)
    del MS
    gc.collect()

    # Top row: density, ion temperature, Prad/Pgas
    Cart = figs.Cartesian(params)
    fig  = plt.figure(figsize=[32.0, 18.5])
    gs   = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[9.5, 9.])
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    im_rho, _  = Cart.plot_xy(fig, axes[0], X, Y, rho, r=r, theta=theta, phi=phi,
                              extend=cv.check_extend(rho['r'], rho_args['lim']), **rho_args)
    im_Ti, _   = Cart.plot_xy(fig, axes[1], X, Y, Ti, r=r, theta=theta, phi=phi,
                              extend='both', **Ti_args)
    im_pres, _ = Cart.plot_xy(fig, axes[2], X, Y, prad_pgas, r=r, theta=theta, phi=phi,
                              extend=cv.check_extend(prad_pgas['r'], pres_args['lim']), **pres_args)
    for im in [im_rho, im_Ti, im_pres]:
        im['r'].set_rasterized(True)

    labels = [r'$\rho \: (\rm{g/cm}^3)$', r'$T_i \: (\rm{K})$', r'$P_{\rm rad}/P_{\rm gas}$']
    for i, (ax, label) in enumerate(zip(axes, labels)):
        ax.set_xlim([-30., 30.])
        ax.set_ylim([-30., 30.])
        ax.set_xticks(np.arange(-30., 31., 10.))
        ax.set_yticks(np.arange(-30., 31., 10.))
        ax.set_aspect('equal')
        ax.set_xlabel(r'$x \: (R_g)$', fontsize=FS)
        ax.set_ylabel(r'$y \: (R_g)$', fontsize=FS)
        opt = dict(ha='left', va='center', color='white', bbox=dict(facecolor='none', edgecolor='none'))
        if i in [0, 2]:
            opt['bbox'] = dict(facecolor='black', alpha=0.4, edgecolor='none')
        ax.text(0.05, 0.90, label, fontsize=FS+12, transform=ax.transAxes, **opt)
        ax.add_patch(patches.Circle((0, 0), params['Rin'], color='k', zorder=3))

    # Bottom row: phase profiles
    plot_profiles([fig.add_subplot(gs[1, i]) for i in range(3)], prof)
    for a in fig.axes:
        a.tick_params(which='major', labelsize=TICK_FS)
    fig.tight_layout()

    output = ROOT / f'PDF/LowMdot_Midplane_{tag}'
    for extension in ('png', 'pdf'):
        path = output.with_suffix('.' + extension)
        print(f'Saving {path}', flush=True)
        fig.savefig(path, dpi=dpi, bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)
    print('Finished.', flush=True)


def load_phase_profiles(n0, n1):
    d  = f'{cv.user_path}/Averages/Transition_XRB_LowMdot_SANE_HiRes/Reduced_Resolution/Phase_Profiles'
    zs = [dict(np.load(f'{d}/Phase_Profiles_{n}.npz')) for n in range(n0, n1 + 1)]
    r  = zs[0]['r']

    # Trapezoid weights in time
    t = np.array([float(z['t']) for z in zs])
    w = np.ones(1) if t.size == 1 else np.zeros_like(t)
    if t.size > 1:
        dt      = np.diff(t)
        w[:-1] += 0.5 * dt
        w[1:]  += 0.5 * dt
    w /= w.sum()

    # Time-average numerators and masses first, then divide
    out  = {'r': r}
    keys = [k for k in zs[0] if k.startswith('num_') or k.startswith('mass_')]
    for k in keys:
        out[k] = sum(wi * z[k] for wi, z in zip(w, zs))
    for ph in ('total', 'hot', 'cold'):
        for q in ('rho', 'Pmag', 'Pgas', 'Prad', 'Ti', 'Te'):
            out[f'{q}_{ph}'] = out[f'num_{q}_{ph}'] / out[f'mass_{ph}']
    print(f'frames {n0}-{n1}, t = {t[0]:.0f}-{t[-1]:.0f}, weights {np.round(w, 3)}', flush=True)
    return out


def style_axis(ax, FS):
    ax.set_xscale('log')
    ax.set_xlim([R_MIN, R_MAX])
    ax.xaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20, 30]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(labelsize=FS)
    cv.grid(ax, color='black', alpha=0.2)


def phase_profiles(n0, n1):
    z    = load_phase_profiles(n0, n1)
    prof = {'r': z['r']}
    for ph in ('total', 'hot', 'cold'):
        p = {
            'rho'  : z[f'rho_{ph}'],
            'Ti'   : z[f'Ti_{ph}'],
            'Te'   : z[f'Te_{ph}'],
            'Pmag' : z[f'Pmag_{ph}'],
            'Pthm' : z[f'Pgas_{ph}'],
            'Prad' : z[f'Prad_{ph}']
        }
        p['Trad'] = (3. * p['Prad'] / hr.CONSTANTS['aRAD']) ** 0.25
        prof[ph]  = p
    prof['f_hot'] = z['mass_hot'] / (z['mass_hot'] + z['mass_cold'])
    return prof


def plot_profiles(axes, prof):
    lw = 4.
    r  = prof['r']

    # Density
    ax = axes[0]
    ax.plot(r, prof['total']['rho'], color=TOTAL_COLOR, lw=lw, label=r'$\rm{Total}$')
    for phase, color, label in PHASES:
        ax.plot(r, prof[phase]['rho'], color=color, lw=lw, label=label)
    ax.set_ylabel(r'$\langle \rho \rangle_{\rho} \: (\rm{g/cm}^3)$', fontsize=YLAB_FS)

    # Temperatures
    ax = axes[1]
    for key in ('Ti', 'Te', 'Trad'):
        ax.plot(r, prof['total'][key], color=TEMP_COLORS[key], lw=lw, label=TEMP_LABELS[key])
        ax.plot(r, prof['hot'][key],   color=TEMP_COLORS[key], lw=lw - 1., ls='--')
        ax.plot(r, prof['cold'][key],  color=TEMP_COLORS[key], lw=lw - 1., ls='-.')
    ax.set_ylabel(r'$\rm{Temperature} \: (\rm{K})$', fontsize=YLAB_FS)

    # Pressures
    ax     = axes[2]
    labels = {'Pmag' : r'$\rm{Magnetic}$',
              'Prad' : r'$\rm{Radiation}$',
              'Pthm' : r'$\rm{Gas}$'}
    for key in ('Pmag', 'Prad', 'Pthm'):
        ax.plot(r, prof['total'][key], color=PRESSURE_COLORS[key], lw=lw, label=labels[key])
        ax.plot(r, prof['hot'][key],   color=PRESSURE_COLORS[key], lw=lw - 1., ls='--')
        ax.plot(r, prof['cold'][key],  color=PRESSURE_COLORS[key], lw=lw - 1., ls='-.')
    ax.set_ylabel(r'$\langle P \rangle_{\rho} \: (\rm{erg/cm}^3)$', fontsize=YLAB_FS)

    # y limits from the plotted radial range
    inner  = (r >= R_MIN) & (r <= R_MAX)
    groups = [('rho',), ('Ti', 'Te', 'Trad'), ('Pmag', 'Prad', 'Pthm')]
    for ax, keys in zip(axes, groups):
        v = np.concatenate([prof[p][k][inner] for p in ('total', 'hot', 'cold') for k in keys])
        v = v[np.isfinite(v) & (v > 0)]
        ax.set_ylim([10. ** np.floor(np.log10(v.min()) - 0.2), 10. ** np.ceil(np.log10(v.max()) + 0.2)])
    for ax in axes:
        ax.set_yscale('log')
        style_axis(ax, FS)
        ax.set_xlabel(r'$r/R_g$', fontsize=FS)
    axes[1].set_ylim([1.e4, 1.e12])
    axes[2].set_ylim([1.e7, axes[2].get_ylim()[1]])

    # Legends
    axes[0].legend(loc='lower left', fontsize=FS + 2, frameon=False)
    line_styles = (('-',  r'$\rm{Total}$'),
                   ('--', r'$\rm{Hot}\:\rm{Phase}$'),
                   ('-.', r'$\rm{Cold}\:\rm{Phase}$'))
    for ax in axes[1:]:
        h, l = ax.get_legend_handles_labels()
        for ls, lab in line_styles:
            h.append(matplotlib.lines.Line2D([], [], color='0.3', lw=3., ls=ls))
            l.append(lab)
        ax.legend(h, l, loc='lower left', fontsize=FS + 2, frameon=False, ncol=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
                        description="""Full-resolution midplane slices of dump
                        1980 with by-block phase profiles below.""")
    parser.add_argument('--dpi', type=int, required=False, default=300,
                        help = """output dpi""")
    parser.add_argument('--rho_lim', nargs=2, type=float, required=False,
                        default=[1.e-10, 1.e-4],
                        help = """density colorbar limits (g/cm^3)""")
    parser.add_argument('--Ti_lim', nargs=2, type=float, required=False,
                        default=[5.e5, 5.e11],
                        help = """ion temperature colorbar limits (K)""")
    parser.add_argument('--ratio_lim', nargs=2, type=float, required=False,
                        default=[1.e-2, 1.e2],
                        help = """Prad/Pgas colorbar limits""")
    parser.add_argument('--start', type=int, required=False, default=7912,
                        help = """first reduced frame of the phase profiles""")
    parser.add_argument('--end', type=int, required=False, default=7918,
                        help = """last reduced frame of the phase profiles""")
    parser.add_argument('--profiles_only', action='store_true', required=False,
                        help = """draw only the radial-profile row (quick
                        check)""")
    args = parser.parse_args()
    main(**vars(args))
