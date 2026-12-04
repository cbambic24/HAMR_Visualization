"""Appendix time series of the thin SANE: Mdot and phi_BH against time, and the inflow, Coulomb and thermal
timescales and H/R at 10 Rg against the time-averaged Mdot.
"""
import os
import sys
import argparse
import numpy as np
from multiprocessing import Pool
file_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(file_dir, '..', 'Analyze_HAMR_Data'))
import compute_variables as cv
import hamr_read as hr
import analysis as ana
import theory as theory

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.style as style
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
matplotlib.rcParams['text.usetex']         = True
matplotlib.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'
style.use('seaborn-v0_8-bright')

figsize       = [34.0, 22.0]
FS            = 48
INSET_TICK_FS = 26
RES_FS        = 16
RESOLUTION_TRANSITIONS = [7693, 7708]
plt.rcParams['xtick.labelsize'] = FS
plt.rcParams['ytick.labelsize'] = FS

def main(**kwargs):
    sim        = kwargs.get('sim')
    t_start    = kwargs.get('t_start')
    t_end      = kwargs.get('t_end')
    dt_smooth  = kwargs.get('dt_smooth')
    dt_diag    = kwargs.get('dt_diag')
    radius     = kwargs.get('radius')
    MBH        = kwargs.get('MBH')
    nproc      = kwargs.get('nproc')
    dpi        = kwargs.get('dpi')
    save_dir   = kwargs.get('save_dir')

    Analytic = theory.Analytic(hr.CONSTANTS, cgs=True)
    Msun     = hr.CONSTANTS['Msun']
    c        = hr.CONSTANTS['c']
    G        = hr.CONSTANTS['G']
    Rg       = G * MBH * Msun / (c * c)
    Mdot_Edd = Analytic.calc_Mdot_Edd(MBH=MBH, eta=0.179102)

    averages_dir = cv.user_path + f'/Averages/{sim}'
    file_info = {
        'averages_dir' : averages_dir,
        'file_number'  : -1,
        'start_file'   : -1,
        'end_file'     : -1,
        'reduced'      : True
    }
    TS    = cv.Time_Series()
    fnums = TS.get_fnums(**file_info)
    prof_args = {
        'averages_dir' : averages_dir,
        'fnums'        : fnums,
        'keys'         : ['Mdot_sigma', 'Phi_BH', 'Dtheta2', 'vphi', 'Vol', 'rho0', 't', 'r', 'a'],
        'reduced'      : True
    }
    profiles = TS.load_profiles(**prof_args)
    rH       = Analytic.calc_R_Horizon(float(profiles[str(fnums[0])]['a']))

    # Time series over the whole run; Mdot and Phi_BH at the horizon, H/R and v_phi at r = radius
    time, Mdot   = TS.calc_time_series('Mdot_sigma', profiles, r0=rH)
    time, Phi_BH = TS.calc_time_series('Phi_BH',     profiles, r0=rH)
    time, rho0   = TS.calc_time_series('rho0',       profiles)
    time, HoR2   = TS.calc_time_series('Dtheta2',    profiles, r0=radius, vol=True)
    time, vphi   = TS.calc_time_series('vphi',       profiles, r0=radius, vol=True)
    fnum   = np.array(sorted(int(k) for k in profiles))
    r_disk = np.array([profiles[str(n)]['r'][np.argmin(np.abs(profiles[str(n)]['r'] - radius))] for n in fnum])
    HoR    = np.sqrt(HoR2)
    Omega  = vphi * c / (r_disk * Rg)
    del profiles

    # Boxcar averages with constant edges over the whole run
    dT               = time[-1] - time[0]
    Mdot_smooth      = ana.Tools.smooth(Mdot, dt_smooth, dT, edge='constant')
    Mdot_diag_smooth = ana.Tools.smooth(Mdot, dt_diag,   dT, edge='constant')
    phi_BH           = Phi_BH / np.sqrt(Mdot_smooth * Rg * Rg * c)
    Mdot_code        = Mdot / (rho0 * Rg * Rg * c)
    x                = Mdot_diag_smooth / Mdot_Edd

    vis = (time >= t_start) & (time <= t_end)
    timescales = load_timescales(averages_dir, fnum[vis], radius)

    # Thermal time 1/(alpha Omega), alpha = band Maxwell stress / band (P_gas + P_rad); numerator and
    # denominator boxcar-averaged over dt_diag before the ratio
    num, den = band_sums(averages_dir, fnum[vis], HoR[vis], radius, nproc)
    dT_vis   = time[vis][-1] - time[vis][0]
    num      = ana.Tools.smooth(num, dt_diag, dT_vis, edge='constant')
    den      = ana.Tools.smooth(den, dt_diag, dT_vis, edge='constant')
    thermal  = 1. / (num / den * Omega[vis])

    fig, ax = plt.subplots(2, 2, figsize=figsize, sharex='col')
    a0, a2, a1, a3 = ax.flat

    # (a) Mdot in Eddington and code units, with the late-time inset
    a0.plot(time[vis] / 1.e4, Mdot[vis] / Mdot_Edd, color='black', lw=2)
    a0.set_yscale('log')
    a0.set_ylim([1.e-8, 1.e-2])
    a0.set_ylabel(r'$\dot M / \dot M_{\rm Edd}$', fontsize=FS)
    tw = a0.twinx()
    tw.plot(time[vis] / 1.e4, Mdot_code[vis], color='black', alpha=0.3, lw=2)
    tw.set_yscale('log')
    tw.set_ylim([1.e-3, 2.])
    tw.set_ylabel(r'$\dot M \: (\rho_0 R_g^2 c)$', fontsize=FS)
    tw.tick_params(axis='y', labelsize=FS)
    plot_inset(a0, time, Mdot / Mdot_Edd, fnum, vis & (time >= 19.e4))

    # (b) phi_BH
    a1.axhline(32., color='purple', ls='--', lw=2., zorder=1,
               label=r'$\mathrm{Thin\text{--}disk\ MAD\ limit}{:}\ \phi_{\rm BH}\approx32$')
    a1.plot(time[vis] / 1.e4, phi_BH[vis], color='black', lw=2, zorder=2)
    a1.set_ylabel(r'$\phi_{\rm BH}$', fontsize=FS)
    a1.set_ylim(0., 120.)
    a1.legend(loc='upper left', frameon=False, fontsize=FS - 6)

    for a in (a0, a1):
        a.set_xlim([t_start / 1.e4, t_end / 1.e4])
        a.xaxis.set_major_locator(mticker.MultipleLocator(2.))
        a.set_xlabel(r'${\rm Time} \: (10^4 R_g/c)$', fontsize=FS)
        for n in RESOLUTION_TRANSITIONS:
            a.axvline(time[fnum == n][0] / 1.e4, color='0.35', ls='--', lw=1.5, alpha=0.65, zorder=0)

    # (c) timescales and (d) H/R at r = radius
    plt_args = {
        's'          : 8,
        'alpha'      : 0.45,
        'marker'     : 'o',
        'linewidths' : 0,
        'rasterized' : True
    }
    a2.scatter(x[vis], timescales['Inflow'],  color='black',      **plt_args)
    a2.scatter(x[vis], timescales['Coulomb'], color='darkorange', **plt_args)
    a2.scatter(x[vis], thermal,               color='dodgerblue', **plt_args)
    a2.set_yscale('log')
    a2.set_ylim([1.e-3, 1.e7])
    a2.set_ylabel(r'${\rm Timescale}\ ({\rm s})$', fontsize=FS)
    legend_handles = [
        Line2D([0], [0], color='black',      lw=2, label=r'$\rm Inflow$'),
        Line2D([0], [0], color='darkorange', lw=2, label=r'$\rm Coulomb\ energy\ exchange$'),
        Line2D([0], [0], color='dodgerblue', lw=2, label=r'$\rm Thermal$')
    ]
    a2.legend(handles=legend_handles, frameon=False, fontsize=FS - 4, loc='upper right',
              bbox_to_anchor=(1., 0.88))

    a3.scatter(x[vis], HoR[vis], color='black', **plt_args)
    a3.set_yscale('log')
    a3.set_ylim([0.1, 1.])
    a3.yaxis.set_major_locator(mticker.FixedLocator([1.e-1, 1.e0]))
    a3.yaxis.set_major_formatter(mticker.LogFormatterMathtext(base=10))
    a3.yaxis.set_minor_formatter(mticker.NullFormatter())
    a3.set_ylabel(r'$\langle H_\rho/R\rangle_\rho$', fontsize=FS)

    for a in (a2, a3):
        a.text(0.96, 0.96, rf'$r={radius:g}\,R_g$', transform=a.transAxes, fontsize=FS + 4,
               ha='right', va='top')
        a.set_xscale('log')
        a.set_xlim([1.e-6, 1.e-2])
        a.set_xlabel(r'$\langle\dot M\rangle_t / \dot M_{\rm Edd}$', fontsize=FS)
    for a in ax.flat:
        cv.grid(a, alpha=0.2, color='black')
    for a, lab in zip((a0, a1, a2, a3), 'abcd'):
        a.text(0.03, 0.04, rf'$({lab})$', transform=a.transAxes, fontsize=FS + 4,
               ha='left', va='bottom', zorder=5)

    # Shared x within each column: x label only on the bottom panel
    for a in (a0, a2):
        a.set_xlabel('')
        a.tick_params(labelbottom=False)

    print("Saving figure ...", flush=True)
    fig.tight_layout(w_pad=6., h_pad=0.5)
    for ext in ['png', 'pdf']:
        fig.savefig(f'{save_dir}/Time_Series_Appendix.{ext}', dpi=dpi)
    plt.close()

def plot_inset(ax, time, y, fnum, mask):
    """Late-time Mdot / Mdot_Edd across the resolution transitions, with the grid sizes."""
    ins = ax.inset_axes([0.45, 0.08, 0.51, 0.36])
    ins.set_facecolor('white')
    ins.plot(time[mask] / 1.e4, y[mask], color='black', lw=1.5, zorder=2)
    for n in RESOLUTION_TRANSITIONS:
        ins.axvline(time[fnum == n][0] / 1.e4, color='0.35', ls='--', lw=1., alpha=0.7, zorder=1)
    ins.set_xlim(time[mask][0] / 1.e4, time[mask][-1] / 1.e4)
    pad = 0.08 * (y[mask].max() - y[mask].min())
    ins.set_ylim(y[mask].min() - pad, y[mask].max() + pad)
    ins.tick_params(axis='both', labelsize=INSET_TICK_FS)
    ins.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ins.yaxis.get_offset_text().set_fontsize(INSET_TICK_FS)
    ins.grid(alpha=0.15, color='black')

    box = dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.5)
    ins.text(0.03, 0.94, r'$(1632\!\times\!576\!\times\!512)$', transform=ins.transAxes,
             ha='left', va='top', fontsize=RES_FS, bbox=box)
    x_fine = time[fnum == RESOLUTION_TRANSITIONS[-1]][0] / 1.e4
    ins.text(x_fine + 0.01, 0.94, r'$(13056\!\times\!4608\!\times\!4096)$',
             transform=ins.get_xaxis_transform(), ha='left', va='top', fontsize=RES_FS, bbox=box)

def load_timescales(averages_dir, fnums, radius):
    """Inflow and Coulomb timescales (s) at the radius nearest `radius` of each Timescales file."""
    out = {'Inflow' : np.zeros(len(fnums)), 'Coulomb' : np.zeros(len(fnums))}
    for i, n in enumerate(fnums):
        with np.load(f'{averages_dir}/Reduced_Resolution/Timescales/Timescales_{n}.npz') as z:
            j = np.argmin(np.abs(z['r'] - radius))
            out['Inflow'][i]  = z['Inflow'][j]
            out['Coulomb'][i] = z['Coulomb'][j]
    return out

def band_sum(args):
    """Total Maxwell stress and P_gas + P_rad summed over |theta - pi/2| < H/R at the radius nearest `radius`."""
    averages_dir, n, HoR, radius = args
    with np.load(f'{averages_dir}/Reduced_Resolution/Stresses/Stresses_{n}.npz') as st, \
         np.load(f'{averages_dir}/Reduced_Resolution/Slices/Slices_{n}.npz') as sl:
        r     = sl['r'].astype(np.float64)
        theta = sl['theta'].astype(np.float64)
        i     = np.argmin(np.abs(r - radius))
        band  = np.abs(theta - np.pi / 2.) < HoR
        num   = ((st['Trphi_Max_mean'][i] + st['Trphi_Max_turb'][i]).astype(np.float64) * band).sum()
        den   = ((sl['Pthm'][i] + sl['Prad'][i]).astype(np.float64) * band).sum()
    return num, den

def band_sums(averages_dir, fnums, HoR, radius, nproc):
    args = [(averages_dir, int(n), float(h), radius) for n, h in zip(fnums, HoR)]
    with Pool(nproc) as pool:
        sums = np.array(pool.map(band_sum, args, chunksize=8))
    return sums[:, 0], sums[:, 1]

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
                        description="""Appendix time series of the thin SANE.""")
    parser.add_argument('--sim', type=str, required=False, default='Transition_XRB_LowMdot_SANE_HiRes',
                        help = """simulation""")
    parser.add_argument('--t_start', type=float, required=False, default=5.e4,
                        help = """starting time (Rg/c)""")
    parser.add_argument('--t_end', type=float, required=False, default=2.e5,
                        help = """ending time (Rg/c)""")
    parser.add_argument('--dt_smooth', type=float, required=False, default=17000.,
                        help = """Mdot averaging interval for phi_BH (Rg/c)""")
    parser.add_argument('--dt_diag', type=float, required=False, default=15000.,
                        help = """averaging interval of <Mdot>_t and of the thermal time (Rg/c)""")
    parser.add_argument('--radius', type=float, required=False, default=10.,
                        help = """radius of the timescales and H/R (Rg)""")
    parser.add_argument('--MBH', type=float, required=False, default=10.,
                        help = """black hole mass in Msun""")
    parser.add_argument('--nproc', type=int, required=False, default=32,
                        help = """processes for the Stresses/Slices band sums""")
    parser.add_argument('--dpi', type=int, required=False, default=150,
                        help = """dpi of the saved figure""")
    parser.add_argument('--save_dir', type=str, required=False, default=f'{cv.user_path}/PDF',
                        help = """output directory""")
    args = parser.parse_args()
    main(**vars(args))
