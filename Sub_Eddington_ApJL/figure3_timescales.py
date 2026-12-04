"""Disk profiles of the thin SANE (Transition_XRB_LowMdot_SANE_HiRes, reduced 7912-7918): Sigma, H/R (total, hot and
cold phases), timescales and phi_mid, with gas- and radiation-dominated Shakura-Sunyaev disks and the thin MAD for
reference.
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
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.style as style
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
style.use('seaborn-v0_8-bright')
matplotlib.rcParams['figure.dpi']          = 300
matplotlib.rcParams['text.usetex']         = True
matplotlib.rcParams['text.latex.preamble'] = r'\usepackage{amsmath,amssymb}'

R_MIN, R_MAX  = 2., 30.
COLD_HOR_RMIN = 3.      # cold-phase H/R not plotted inside (stray cold cells)
ALPHA_SS      = 0.1
ETA           = 0.179
F_MIN         = 0.01    # Shakura-Sunyaev curves drawn where f = 1 - sqrt(r_ISCO/r) >= F_MIN

NAME      = r'$\rm{Thin} \: \rm{SANE}$'
COLOR     = '#33BBEE'
MAD       = 'Thin_RAD_MAD_HiRes2'
MAD_RANGE = [29110, 30504]
MAD_NAME  = r'$\rm{Thin} \: \rm{MAD}$'
MAD_COLOR = 'darkorange'

PHASES     = [('hot',  '#EE7733', r'$\rm{Hot}\:\rm{Phase}$'),
              ('cold', '#0077BB', r'$\rm{Cold}\:\rm{Phase}$')]
TIMESCALES = [('Inflow',  'black',   r'$\rm{Inflow}$'),
              ('Coulomb', '#EE7733', r'$\rm{Coulomb} \: \rm{Collisions}$'),
              ('Compton', '#0077BB', r'$\rm{Radiative} \: \rm{Cooling}$')]

def main(**kwargs):
    sim            = kwargs.get('sim')
    start          = kwargs.get('start')
    end            = kwargs.get('end')
    MBH            = kwargs.get('MBH')
    stress_dir     = kwargs.get('stress_dir')
    timescale_file = kwargs.get('timescale_file')
    cool_sim       = kwargs.get('cool_sim')
    cool_file      = kwargs.get('cool_file')
    save_dir       = kwargs.get('save_dir')

    Theory = theory.Analytic(hr.CONSTANTS, cgs=True)
    Msun   = hr.CONSTANTS['Msun']
    c      = hr.CONSTANTS['c']
    G      = hr.CONSTANTS['G']
    Rg     = G * MBH * Msun / (c * c)

    # Disk profiles of the thin SANE and the thin MAD
    p  = load_disk_profiles(sim, [start, end], Theory, MBH, Rg, c)
    pm = load_disk_profiles(MAD, MAD_RANGE, Theory, MBH, Rg, c)

    # Thermal time 1/(alpha Omega)
    Omega            = p['OmOmK'] * Theory.calc_OmegaK(MBH, p['a'], p['r'])
    p['r_heat'], alpha = calc_alpha(sim, [start, end], p['HoR'], p['r'], stress_dir)
    p['t_heat']      = 1. / (alpha * np.interp(np.log(p['r_heat']), np.log(p['r']), Omega))

    # Scale heights of the hot and cold phases
    phases         = calc_phase_HoR(sim, [start, end])
    phases['cold'] = np.where(phases['r'] >= COLD_HOR_RMIN, phases['cold'], np.nan)

    # Timescales
    ts            = load_timescales(sim, timescale_file)
    ts['Compton'] = load_timescales(cool_sim, cool_file)['Compton']

    # Shakura-Sunyaev disks at the simulation's accretion rate
    Edd    = Theory.calc_Mdot_Edd(MBH=MBH, eta=ETA)
    mdot   = calc_Mdot_horizon(sim, [start, end], Theory, p['a']) / Edd
    r_ss   = np.logspace(np.log10(R_MIN), np.log10(R_MAX), 600)
    ss     = calc_shakura_sunyaev(Theory, MBH, Rg, c, mdot, r_ss, p['a'], gas_dominated=True)
    ssr    = calc_shakura_sunyaev(Theory, MBH, Rg, c, mdot, r_ss, p['a'], gas_dominated=False)
    ts_ss  = ss['r']  * Rg / (np.abs(ss['vr'])  * c)
    ts_ssr = ssr['r'] * Rg / (np.abs(ssr['vr']) * c)
    print(f'{sim} {start}-{end}: Mdot = {mdot:.4e} Mdot_Edd', flush=True)

    t_lc = 2. * G * MBH * Msun / c ** 3
    fig  = plot_disk_timescales(p, pm, ss, ssr, phases, ts, ts_ss, ts_ssr, t_lc)

    os.makedirs(save_dir, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{save_dir}/LowMdot_Disk_Timescales_{start}_{end}.{ext}', format=ext)
    plt.close(fig)
    print(f'Saved {save_dir}/LowMdot_Disk_Timescales_{start}_{end}', flush=True)

def load_disk_profiles(sim, file_range, Theory, MBH, Rg, c):
    """Time-averaged Sigma, H/R, Omega/Omega_K and phi_mid vs r."""
    averages_dir = f'{cv.user_path}/Averages/{sim}'
    Profs        = cv.Profiles()
    file_info    = {
        'averages_dir' : averages_dir,
        'file_number'  : -1,
        'start_file'   : file_range[0],
        'end_file'     : file_range[1],
        'reduced'      : True
    }
    fnums = Profs.get_fnums(**file_info)

    keys     = ['Vol', 'Dtheta2', 'vphi', 'Mdot_sigma', 'Phi_mid', 'r', 'a', 't']
    profiles = Profs.load_profiles(averages_dir=averages_dir, fnums=fnums, reduced=True, keys=keys)
    Profs.check_AMR(fnums, profiles)
    p0 = profiles[f'{Profs.fnums0}']
    r  = np.asarray(p0['r'], dtype=np.float64)
    a  = float(p0['a'])

    out          = {'r' : r, 'a' : a}
    Vol          = Profs.time_avg('Vol', profiles, fnums=fnums)
    out['Sigma'] = Vol * Rg / (2. * np.pi * r * r)
    out['HoR']   = np.sqrt(Profs.time_avg('Dtheta2', profiles, fnums=fnums, vol=True))
    vphi         = Profs.time_avg('vphi', profiles, fnums=fnums, vol=True)
    out['OmOmK'] = vphi * c / (r * Rg * Theory.calc_OmegaK(MBH, a, r))

    # phi_mid = -Phi_mid(<r) / sqrt(<Mdot>_t Rg^2 c), Phi_mid integrated from the horizon, <Mdot>_t at 5 Rg
    Mdot5   = Profs.time_avg('Mdot_sigma', profiles, fnums=fnums)[np.argmin(np.abs(r - 5.))]
    dPhi    = -Profs.time_avg('Phi_mid', profiles, fnums=fnums) / np.sqrt(Mdot5 * Rg * Rg * c)
    log_r   = np.log(r)
    dx1     = (log_r[-1] - log_r[0]) / (len(log_r) - 1)
    r_H     = Theory.calc_R_Horizon(a)
    outside = r >= r[np.argmin(np.abs(r - r_H))]
    out['PhiMid'] = np.where(outside, np.cumsum(np.where(outside, dPhi * dx1, 0.)), np.nan)
    return out

def calc_alpha(sim, file_range, HoR_prof, r_prof, stress_dir):
    """alpha = total Maxwell stress / (P_gas + P_rad) within |theta - pi/2| < H/R (H/R interpolated onto the r grid
    of the Slices)."""
    base = f'{cv.user_path}/Averages/{sim}/Reduced_Resolution'
    t, num, den, r = [], [], [], None
    for n in range(file_range[0], file_range[1] + 1):
        with np.load(f'{base}/{stress_dir}/Stresses_{n}.npz') as st, np.load(f'{base}/Slices/Slices_{n}.npz') as sl:
            if r is None:
                r    = sl['r'].astype(float)
                th   = sl['theta'].astype(float)
                band = np.abs(th[None, :] - np.pi / 2.) < np.interp(np.log(r), np.log(r_prof), HoR_prof)[:, None]
            T = (st['Trphi_Max_mean'] + st['Trphi_Max_turb']).astype(float)
            num.append((T * band).sum(-1))
            den.append(((sl['Pthm'] + sl['Prad']).astype(float) * band).sum(-1))
            t.append(float(sl['t']))
    dt = np.diff(t)
    w  = np.append(dt, dt[-1])
    return r, np.average(num, axis=0, weights=w) / np.average(den, axis=0, weights=w)

def calc_phase_HoR(sim, file_range):
    """H/R of the hot and cold phases: sqrt of the time average of Dtheta2 / Vol."""
    directory = f'{cv.user_path}/Averages/{sim}/Reduced_Resolution/Multiphase_Slices'
    times, moments = [], {phase : [] for phase, _, _ in PHASES}
    for number in range(file_range[0], file_range[1] + 1):
        with np.load(f'{directory}/Multiphase_Slices_{number}.npz') as data:
            r = data['r'].astype(float)
            for phase in moments:
                num = data[f'Dtheta2_{phase}'].astype(float)
                den = data[f'Vol_{phase}_prof'].astype(float)
                moments[phase].append(num / den)
            times.append(float(data['t']))
    dt      = np.diff(times)
    weights = np.append(dt, dt[-1])
    out     = {'r' : r}
    for phase in moments:
        out[phase] = np.sqrt(np.average(moments[phase], axis=0, weights=weights))
    return out

def load_timescales(sim, file_name):
    path = cv.get_save_dir(sim, 'Averages', 'Timescales', reduced=True) + f'/{file_name}.npz'
    with np.load(path, allow_pickle=True) as z:
        return {key : np.asarray(z[key], dtype=np.float64) for key in ['r'] + [k for k, _, _ in TIMESCALES]}

def calc_Mdot_horizon(sim, file_range, Theory, a):
    """Time-averaged Mdot_sigma (g/s) at the horizon."""
    averages_dir = f'{cv.user_path}/Averages/{sim}'
    Profs        = cv.Profiles()
    fnums        = Profs.get_fnums(averages_dir=averages_dir, file_number=-1, start_file=file_range[0],
                                   end_file=file_range[1], reduced=True)
    profiles     = Profs.load_profiles(averages_dir=averages_dir, fnums=fnums, reduced=True,
                                       keys=['Mdot_sigma', 'r', 'a', 't'])
    r    = np.asarray(profiles[str(fnums[0])]['r'], dtype=np.float64)
    Mdot = Profs.time_avg('Mdot_sigma', profiles, fnums=fnums)
    return abs(Mdot[np.argmin(np.abs(r - Theory.calc_R_Horizon(a)))])

def calc_shakura_sunyaev(Theory, MBH, Rg, c, mdot, r, a, gas_dominated):
    """Sigma, H/R and v^r/c of a Shakura-Sunyaev disk. Gas-dominated: electron scattering inside the radius where it
    meets the free-free solution, free-free outside. Radiation-dominated: electron scattering with the zero-torque
    factor f."""
    Mdot = mdot * Theory.calc_Mdot_Edd(MBH=MBH, eta=ETA)
    SSol = theory.Shakura_Sunyaev(mdot, hr.CONSTANTS, MBH=MBH, R0=r, alpha=ALPHA_SS, eta=ETA,
                                  gas_dominated=gas_dominated, radiation_dominated=not gas_dominated)
    keep = SSol.calc_f_inner(a) >= F_MIN
    if gas_dominated:
        use_es = SSol.Sigma['es'] <= SSol.Sigma['ff']
        Sigma  = np.where(use_es, SSol.Sigma['es'], SSol.Sigma['ff'])
        HoR    = np.where(use_es, SSol.HoR['es'],   SSol.HoR['ff'])
        Sigma  = np.where(keep, Sigma, np.nan)
        HoR    = np.where(keep, HoR,   np.nan)
    else:
        Sigma  = np.where(keep, SSol.calc_Sigma_rad_es_inner(a), np.nan)
        HoR    = np.where(keep, SSol.calc_HoR_rad_es_inner(a),   np.nan)
    return {'r' : r, 'Sigma' : Sigma, 'HoR' : HoR, 'vr' : -Mdot / (2. * np.pi * r * Rg * Sigma) / c}

def style_axis(ax, FS):
    ax.set_xscale('log')
    ax.set_xlim([R_MIN, R_MAX])
    ax.xaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20, 30]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(labelsize=FS)
    cv.grid(ax, color='black', alpha=0.2)

def in_range(r, q):
    q = q[(r >= R_MIN) & (r <= R_MAX)]
    return q[np.isfinite(q)]

def decade_ylim(arrays):
    lo = min(a.min() for a in arrays)
    hi = max(a.max() for a in arrays)
    return [10.**(np.floor(np.log10(lo))), 10.**(np.ceil(np.log10(hi)))]

def prune_top_tick(ax):
    """Hide the top tick label so it does not overlap the panel above."""
    top = ax.get_ylim()[1]
    for tick in ax.yaxis.get_major_ticks():
        if np.isclose(tick.get_loc(), top, rtol=1.e-6):
            tick.label1.set_visible(False)

def plot_disk_timescales(p, pm, ss, ssr, phases, ts, ts_ss, ts_ssr, t_lc):
    FS         = 14
    legend_fs  = FS - 4
    plt.rcParams['xtick.labelsize'] = FS
    plt.rcParams['ytick.labelsize'] = FS

    fig  = plt.figure(figsize=[5.2, 9.8])
    gs   = gridspec.GridSpec(4, 1, figure=fig, hspace=0.)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(4)]
    for ax in axes[1:]:
        ax.sharex(axes[0])

    ss_label  = (r'$\rm{Shakura}\text{-}\rm{Sunyaev}{:} \: \rm{gas}\text{-}\rm{dominated}, \: \alpha = %g$'
                 % ALPHA_SS)
    ssr_label = (r'$\rm{Shakura}\text{-}\rm{Sunyaev}{:} \: \rm{radiation}\text{-}\rm{dominated}, \: \alpha = %g$'
                 % ALPHA_SS)
    legend_frame = {
        'frameon'    : True,
        'fancybox'   : True,
        'framealpha' : 0.8
    }

    # Sigma
    ax = axes[0]
    ax.plot(p['r'], p['Sigma'], lw=1.5, color=COLOR)
    ss_line,  = ax.plot(ss['r'],  ss['Sigma'],  lw=1.5, ls=':',  color='black')
    ssr_line, = ax.plot(ssr['r'], ssr['Sigma'], lw=1.5, ls='-.', color='black')
    ax.set_yscale('log')
    ax.set_ylim(decade_ylim([in_range(p['r'], p['Sigma']), in_range(ss['r'], ss['Sigma']),
                             in_range(ssr['r'], ssr['Sigma'])]))
    ax.set_ylabel(r'$\Sigma \: (\rm{g/cm}^2)$', fontsize=FS)
    ax.legend([ss_line, ssr_line], [ss_label, ssr_label], loc='center', frameon=False, fontsize=legend_fs)
    style_axis(ax, FS)

    # H/R
    ax = axes[1]
    lines = [ax.plot(p['r'], p['HoR'], lw=1.5, color=COLOR)[0]]
    ax.plot(ss['r'],  ss['HoR'],  lw=1.5, ls=':',  color='black')
    ax.plot(ssr['r'], ssr['HoR'], lw=1.5, ls='-.', color='black')
    for phase, color, _ in PHASES:
        lines.append(ax.plot(phases['r'], phases[phase], lw=1.5, color=color)[0])
    ax.set_yscale('log')
    ax.set_ylim([1.e-3, 0.5])
    ax.set_ylabel(r'$\langle H_{\rho} / R \rangle_{\rho}$', fontsize=FS)
    ax.legend(lines, [r'$\rm{Total}$'] + [label for _, _, label in PHASES],
              loc='lower right', fontsize=legend_fs, **legend_frame)
    style_axis(ax, FS)

    # Timescales
    ax      = axes[2]
    r       = ts['r']
    plotted = []
    for key, color, label in TIMESCALES:
        t = ts[key]
        ax.plot(r, t, lw=1.5, color=color, label=label)
        plotted.append(in_range(r, t))
    ax.plot(p['r_heat'], p['t_heat'], lw=1.5, color='#009988', zorder=1.5, label=r'$\rm{Thermal} \: 1/(\alpha \Omega)$')
    plotted.append(in_range(p['r_heat'], p['t_heat']))
    ax.plot(ss['r'],  ts_ss,  lw=1.5, ls=':',  color='black')
    ax.plot(ssr['r'], ts_ssr, lw=1.5, ls='-.', color='black')
    plotted.append(in_range(ss['r'],  ts_ss))
    plotted.append(in_range(ssr['r'], ts_ssr))
    lc, = ax.plot([R_MIN, R_MAX], [t_lc, t_lc], lw=1.5, color='#AA3377')
    plotted.append(np.array([t_lc, t_lc]))
    ax.set_yscale('log')
    ax.set_ylim(decade_ylim(plotted))
    ax.set_ylabel(r'$\rm{Timescale} \: (\rm{s})$', fontsize=FS)
    ax.add_artist(ax.legend(loc='upper right', fontsize=legend_fs, **legend_frame))
    ax.legend([lc], [r'$\rm{Light} \: \rm{crossing}$ $2R_g/c$'], loc='lower right', frameon=False, fontsize=legend_fs)
    style_axis(ax, FS)

    # phi_mid
    ax = axes[3]
    sane, = ax.plot(p['r'],  p['PhiMid'],  lw=1.5, color=COLOR)
    mad,  = ax.plot(pm['r'], pm['PhiMid'], lw=1.5, color=MAD_COLOR)
    ax.set_yscale('log')
    ax.set_ylim([1.e-2, 1.e2])
    ax.set_ylabel(r'$\phi_{\rm mid} \equiv \Phi_{\rm mid} / \sqrt{\langle \dot{M} \rangle_t R_g^2 c}$', fontsize=FS)
    ax.legend([sane, mad], [NAME, MAD_NAME], loc='lower left', frameon=False, fontsize=legend_fs)
    style_axis(ax, FS)

    for ax in axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)
    axes[-1].set_xlabel(r'$r/R_g$', fontsize=FS)

    fig.tight_layout()
    fig.canvas.draw()
    for ax in axes[1:]:
        prune_top_tick(ax)

    # Legend text 2 points larger than the legend layout
    for legend in fig.findobj(matplotlib.legend.Legend):
        for text in legend.get_texts():
            text.set_fontsize(text.get_fontsize() + 2)
    return fig

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
                        description="""Sigma, H/R, timescales and phi_mid of the thin SANE.""")
    parser.add_argument('--sim', type=str, required=False, default='Transition_XRB_LowMdot_SANE_HiRes',
                        help = """simulation""")
    parser.add_argument('--start', type=int, required=False, default=7912,
                        help = """first reduced frame""")
    parser.add_argument('--end', type=int, required=False, default=7918,
                        help = """last reduced frame""")
    parser.add_argument('--MBH', type=float, required=False, default=10.,
                        help = """black hole mass in Msun""")
    parser.add_argument('--stress_dir', type=str, required=False, default='Stresses_Window10_Sep21',
                        help = """Stresses directory used for alpha""")
    parser.add_argument('--timescale_file', type=str, required=False, default='Timescales_Averaged_bound',
                        help = """timescale file""")
    parser.add_argument('--cool_sim', type=str, required=False, default='LowMdot_SANE_HiRes_Tracer',
                        help = """simulation of the radiative cooling timescale""")
    parser.add_argument('--cool_file', type=str, required=False, default='Timescales_Averaged_bound',
                        help = """timescale file of the radiative cooling timescale""")
    parser.add_argument('--save_dir', type=str, required=False, default=f'{cv.user_path}/PDF',
                        help = """output directory""")
    args = parser.parse_args()
    main(**vars(args))
