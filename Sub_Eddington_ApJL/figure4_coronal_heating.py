"""Radiative efficiency per unit radius, d(eta)/dr, of the thin SANE against Novikov-Thorne, with the luminosity
fractions and an inset of the coronal fraction L_X / L_bol vs r.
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
import matplotlib.gridspec as gridspec
import matplotlib.style as style
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
from matplotlib.font_manager import FontProperties
matplotlib.rcParams['text.usetex']         = True
matplotlib.rcParams['text.latex.preamble'] = r'\usepackage{amsmath,amssymb}'
style.use('seaborn-v0_8-bright')
matplotlib.rcParams['figure.dpi']          = 300

INSET    = [0.62, 0.50, 0.35, 0.21]    # [x0, y0, width, height] in axes fraction
FS       = 14
FS_INSET = 12

COLORS = {
    'red'    : '#CC3311',
    'orange' : '#EE7733',
    'cyan'   : '#33BBEE',
    'inset'  : 'dodgerblue'
}

def main(**kwargs):
    sim      = kwargs.get('sim')
    start    = kwargs.get('start')
    end      = kwargs.get('end')
    MBH      = kwargs.get('MBH')
    save_dir = kwargs.get('save_dir')

    Theory = theory.Analytic(hr.CONSTANTS, cgs=True)
    Msun   = hr.CONSTANTS['Msun']
    c      = hr.CONSTANTS['c']
    G      = hr.CONSTANTS['G']
    Rg     = G * MBH * Msun / (c * c)
    Rg3    = Rg * Rg * Rg
    L_Edd  = Theory.calc_LEdd(MBH=MBH)

    # Time-averaged radiation profiles (qrad_*) and Mdot_sigma
    averages_dir = f'{cv.user_path}/Averages/{sim}'
    Htg_Profs    = cv.Heating_Profiles()
    Profs        = cv.Profiles()
    file_info    = {
        'averages_dir' : averages_dir,
        'file_number'  : -1,
        'start_file'   : start,
        'end_file'     : end,
        'reduced'      : True
    }
    fnums     = Htg_Profs.get_fnums(**file_info)
    prof_args = {
        'averages_dir' : averages_dir,
        'fnums'        : fnums,
        'reduced'      : True
    }
    heating_profiles = Htg_Profs.load_profiles(**prof_args)
    profiles         = Profs.load_profiles(keys=['t', 'r', 'a', 'Mdot_sigma'], **prof_args)

    Q_rad = {}
    for key in heating_profiles[f'{fnums[-1]}'].keys():
        Q_rad[key.removeprefix('qrad_')] = Htg_Profs.time_avg(key, heating_profiles, fnums=fnums)

    p0    = heating_profiles[f'{Htg_Profs.fnums0}']
    r     = p0['r']
    dx1   = p0['dx1']
    a     = profiles[f'{Htg_Profs.fnums0}']['a']
    rH    = Theory.calc_R_Horizon(a)
    rISCO = Theory.calc_R_ISCO(a)

    # Mdot_sigma at 5 Rg normalises d(eta)/dr
    Mdot_of_r = Profs.time_avg('Mdot_sigma', profiles, fnums=fnums)
    r_prof    = profiles[f'{Profs.fnums0}']['r']
    Mdot5     = Mdot_of_r[np.argmin(np.abs(r_prof - 5.))]

    # Ion-electron emission: all regions except the jet
    Q_ie     = Q_rad['cor']     + Q_rad['warm']     + Q_rad['thick']     + Q_rad['phto']     + Q_rad['disk']
    Q_ie_out = Q_rad['cor_out'] + Q_rad['warm_out'] + Q_rad['thick_out'] + Q_rad['phto_out'] + Q_rad['disk_out']

    # Luminosities inside 30 Rg (all and escaping)
    r_lt_30 = (r < 30.)
    L = {}
    for name, Q in (('bol', Q_rad['tot']), ('bol_out', Q_rad['tot_out']),
                    ('cor', Q_rad['cor']), ('cor_out', Q_rad['cor_out']),
                    ('ie',  Q_ie),         ('ie_out',  Q_ie_out)):
        L[name] = np.cumsum(Rg3 * Q * dx1 * r_lt_30)[-1]
    L['jet']     = L['bol']     - L['ie']
    L['jet_out'] = L['bol_out'] - L['ie_out']

    # d(eta)/dr
    plt.rcParams['xtick.labelsize'] = FS
    plt.rcParams['ytick.labelsize'] = FS
    fig = plt.figure(figsize=[5.2, 5.2])
    gs  = gridspec.GridSpec(1, 1, figure=fig)
    ax  = fig.add_subplot(gs[0, 0])

    r_gt_rH = (r > rH)
    ax.plot(r, Theory.calc_dissipation_NT73(r, a) * r_gt_rH, color='black', lw=2)

    # vertical lines at the horizon and ISCO up to d(eta)/dr = 0.2
    ymax_line = np.log10(0.2 / 3.e-4) / np.log10(2. / 3.e-4)
    ax.axvline(x=rH,    ymax=ymax_line, color='black', lw=0.5)
    ax.axvline(x=rISCO, ymax=ymax_line, color='black', lw=0.5, linestyle='--')

    def deta_dr(Q):
        return Rg3 * (1 / r) * (Q / (Mdot5 * c * c)) * r_gt_rH

    # all emission dash-dotted, escaping emission solid
    photo_label = r'$T_i < 10^8 \: {\rm{K}}, \: \tau_{\rm es} < 10$'
    ax.plot(r, deta_dr(Q_ie),              color=COLORS['red'],    lw=1, linestyle='-.', alpha=0.7)
    ax.plot(r, deta_dr(Q_rad['cor']),      color=COLORS['orange'], lw=1, linestyle='-.', alpha=0.7)
    ax.plot(r, deta_dr(Q_rad['phto']),     color=COLORS['cyan'],   lw=1, linestyle='-.', alpha=0.7)
    ax.plot(r, deta_dr(Q_ie_out),          color=COLORS['red'],    lw=1, label=r'$\rm{Ion}\text{-}\rm{electron}$')
    ax.plot(r, deta_dr(Q_rad['cor_out']),  color=COLORS['orange'], lw=1, label=r'$\rm{Corona}$')
    ax.plot(r, deta_dr(Q_rad['phto_out']), color=COLORS['cyan'],   lw=1, label=photo_label)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_ylim([3.e-4, 2.])
    ax.set_xlim(right=30.)
    ax.xaxis.set_major_locator(FixedLocator([1, 10]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r'$r/R_g$',       fontsize=FS)
    ax.set_ylabel(r'$d \eta / dr$', fontsize=FS)
    cv.grid(ax, color='black', alpha=0.2)

    # Luminosity fractions: escaping (all)
    lines = [
        rf"$L_{{\rm bol}}/L_{{\rm Edd}} = {L['bol_out'] / L_Edd:.3f} \: ({L['bol'] / L_Edd:.2f})$",
        rf"$L_{{\rm i\text{{-}}e}}/L_{{\rm bol}} = {L['ie_out'] / L['bol_out']:.2f} \: ({L['ie'] / L['bol']:.2f})$",
        rf"$L_{{\rm jet}}/L_{{\rm bol}} = {L['jet_out'] / L['bol_out']:.2f} \: ({L['jet'] / L['bol']:.2f})$",
        rf"$L_{{X}}/L_{{\rm bol}} = {L['cor_out'] / L['bol_out']:.2f} \: ({L['cor'] / L['bol']:.2f})$"
    ]
    box = {
        'boxstyle'  : 'round,pad=0.4',
        'facecolor' : 'white',
        'edgecolor' : '0.7',
        'linewidth' : 0.5,
        'alpha'     : 0.85
    }
    ax.text(0.96, 0.96, '\n'.join(lines), transform=ax.transAxes, ha='right', va='top',
            fontsize=FS-2, linespacing=1.4, bbox=box)

    # legend 1 pt larger than the default legend size
    leg_FS = FontProperties(size=plt.rcParams['legend.fontsize']).get_size_in_points() + 1
    ax.legend(loc='upper left', frameon=False, fontsize=leg_FS)

    fig.tight_layout()

    # Inset: coronal fraction of the escaping ion-electron emission vs r
    axi       = ax.inset_axes(INSET)
    Q_cor_out = np.array(Q_rad['cor_out'], dtype=np.float64)
    Q_ie_out  = np.array(Q_ie_out,         dtype=np.float64)
    Q_cor_out[r < rH] = np.nan
    Q_ie_out[ r < rH] = np.nan
    axi.plot(r, Q_cor_out / Q_ie_out, color=COLORS['inset'], lw=1)

    axi.set_xscale('log')
    axi.set_yscale('log')
    axi.set_ylim([1.e-1, 2.])
    axi.set_xlabel(r'$r/R_g$',               fontsize=FS_INSET, labelpad=1)
    axi.set_ylabel(r'$L_{X} / L_{\rm bol}$', fontsize=FS_INSET, labelpad=1)
    cv.grid(axi, color='black', alpha=0.2)
    axi.set_xlim(2, 30)
    axi.xaxis.set_major_locator(FixedLocator([2, 5, 10, 30]))
    axi.xaxis.set_major_formatter(ScalarFormatter())
    axi.xaxis.set_minor_formatter(NullFormatter())
    axi.tick_params(labelsize=FS_INSET, pad=1.5)
    axi.set_facecolor('white')

    os.makedirs(save_dir, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{save_dir}/Coronal_Heating_Efficiency_Inset_{sim}_{start}_{end}.{ext}', format=ext)
    plt.close(fig)
    print(f'Saved {save_dir}/Coronal_Heating_Efficiency_Inset_{sim}_{start}_{end}', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
                        description="""Radiative efficiency and coronal heating fraction of the thin SANE.""")
    parser.add_argument('--sim', type=str, required=False, default='LowMdot_SANE_HiRes_Tracer',
                        help = """simulation""")
    parser.add_argument('--start', type=int, required=False, default=7866,
                        help = """first reduced frame""")
    parser.add_argument('--end', type=int, required=False, default=7873,
                        help = """last reduced frame""")
    parser.add_argument('--MBH', type=float, required=False, default=10.,
                        help = """black hole mass in Msun""")
    parser.add_argument('--save_dir', type=str, required=False, default=f'{cv.user_path}/PDF',
                        help = """output directory""")
    args = parser.parse_args()
    main(**vars(args))
