"""Figure 5: J^2 (full-resolution dump) and the total | coronal emission of the thin SANE, with z/R profiles at 6 and
10 Rg of the Maxwell r-phi stress (top) and the emission (bottom).
"""
import os
import sys
import argparse
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import griddata
file_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(file_dir, '..', 'Analyze_HAMR_Data'))
import compute_variables as cv
import analysis as ana
import hamr_read as hr
import theory as theory

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.style as style
from matplotlib.ticker import FixedLocator
import cmasher as cmr
matplotlib.rcParams['text.usetex'] = True
style.use('seaborn-v0_8-bright')
matplotlib.rcParams['figure.dpi']  = 300
import figs

FS      = 28
TICK_FS = FS + 12
LAB_FS  = FS + 10
plt.rcParams['xtick.labelsize'] = FS
plt.rcParams['ytick.labelsize'] = FS

# Figure size and map placement (inches); each map rectangle holds the map and its colorbar
W, H     = 32.09, 20.15
MAP_X0   = 1.277
MAP_W    = 9.08
MAP_H    = 8.53
MAP_Y0   = {'J2' : 11.14, 'Q' : 1.36}
PROF_X0  = [0.425, 0.75]               # figure fraction
PROF_W   = 0.24

INSET_X  = [1., 12.]                   # inset R range (Rg); z range keeps the inset box aspect
INSET_Z  = 0.5 * 3. * (12. - 1.) / 7.
INSET_LW   = 1.
INSET_GLOW = [(w, 0.06) for w in range(8, 0, -1)]

JET_LEVEL = 0.99
JET_FLOOR = 1.e-8
JET_LW    = 1.5

COLORS = {
    'cyan'   : '#33BBEE',
    'orange' : '#EE7733'
}

YLABEL_S = (r'$\langle \mathcal{T}^r_{\varphi, \rm{Max}} \rangle_{\varphi} / '
            r'\langle P_{\rm gas} + P_{\rm rad} \rangle_{\varphi H}$')
YLABEL_Q = r'$\langle G_t \rangle_\varphi \, R_g^3 / L_{\rm Edd}$'

def main(**kwargs):
    sim         = kwargs.get('sim')
    start       = kwargs.get('start')
    end         = kwargs.get('end')
    mean_start  = kwargs.get('mean_start')
    mean_end    = kwargs.get('mean_end')
    tracer_sim  = kwargs.get('tracer_sim')
    qrad_file   = kwargs.get('qrad_file')
    j2_sim      = kwargs.get('j2_sim')
    j2_file     = kwargs.get('j2_file')
    lowres      = kwargs.get('lowres')
    phi_block   = kwargs.get('phi_block')
    pole_deg    = kwargs.get('pole_mask_deg')
    radii       = kwargs.get('radii')
    zmax        = kwargs.get('zmax')
    slim        = kwargs.get('slim')
    qlim        = kwargs.get('qlim')
    x_max       = kwargs.get('x_max')
    stride      = kwargs.get('stride')
    lim_min     = kwargs.get('lim_min')
    lim_max     = kwargs.get('lim_max')
    jet_sigma   = kwargs.get('jet_smooth')
    jet_min     = kwargs.get('jet_min_cells')
    MBH         = kwargs.get('MBH')
    dpi         = kwargs.get('dpi')
    save_dir    = kwargs.get('save_dir')

    Theory = theory.Analytic(hr.CONSTANTS, cgs=True)
    c      = hr.CONSTANTS['c']
    Rg     = hr.CONSTANTS['G'] * MBH * hr.CONSTANTS['Msun'] / (c * c)
    L_Edd  = Theory.calc_LEdd(MBH=MBH)
    norm   = Rg * Rg * Rg / L_Edd

    # Profiles: Maxwell stress and hot/cold H/R of the HR run, emission of the tracer run
    stress     = maxwell_profiles(sim, start, end, mean_start, mean_end, radii, zmax)
    r_h, HoR   = phase_HoR(sim, start, end)
    heat_file  = (f'{cv.user_path}/Averages/{tracer_sim}/Reduced_Resolution/'
                  f'Heating_Slices/Heating_Slices_{qrad_file}.npz')
    emission   = {r0 : emission_profile(heat_file, r0, zmax, norm) for r0 in radii}

    # Maps
    d1   = read_j2(j2_sim, j2_file, x_max, lowres, phi_block, pole_deg, MBH)
    d2   = load_qrad(heat_file, norm, x_max, stride, jet_sigma, jet_min)
    Cart = figs.Cartesian({'a' : d1['a']})
    rH   = Theory.calc_R_Horizon(d1['a'])

    fig  = plt.figure(figsize=[W, H])
    ax_j = fig.add_axes([MAP_X0 / W, MAP_Y0['J2'] / H, MAP_W / W, MAP_H / H])
    ax_q = fig.add_axes([MAP_X0 / W, MAP_Y0['Q'] / H,  MAP_W / W, MAP_H / H])
    plot_j2_panel(fig, ax_j, Cart, d1, rH, x_max)
    plot_mirror_panel(fig, ax_q, Cart, d2, rH, x_max, lim_min, lim_max)

    # Profile panels share the height of the map frames
    fig.canvas.draw()
    axes = {}
    for row, ax_map in (('s', ax_j), ('q', ax_q)):
        p = ax_map.get_position()
        for j, r0 in enumerate(radii):
            axes[row, r0] = fig.add_axes([PROF_X0[j], p.y0, PROF_W, p.height])

    for r0 in radii:
        ax = axes['s', r0]
        style_profile(ax, r0, zmax, slim, HoR, r_h)
        ax.plot(stress[r0]['x'], stress[r0]['total'], color=COLORS['cyan'],   lw=2.5,
                label=r'$\rm{Total}$')
        ax.plot(stress[r0]['x'], stress[r0]['turb'],  color=COLORS['orange'], lw=2.5,
                label=r'$\rm{Turbulent}$')
        ax.set_ylabel(YLABEL_S, fontsize=LAB_FS, labelpad=24)

        # Non-positive emission is not drawn on the log axis
        x, q, qc = emission[r0]
        ax = axes['q', r0]
        style_profile(ax, r0, zmax, qlim, HoR, r_h)
        ax.plot(x, np.where(q  > 0, q,  np.nan), color=COLORS['cyan'],   lw=2.5,
                label=r'$\rm{Total}$')
        ax.plot(x, np.where(qc > 0, qc, np.nan), color=COLORS['orange'], lw=2.5,
                label=r'$\rm{Corona}$')
        ax.set_ylabel(YLABEL_Q, fontsize=LAB_FS, labelpad=24)

    legend_args = {
        'loc'        : 'lower left',
        'fontsize'   : FS + 6,
        'frameon'    : True,
        'fancybox'   : True,
        'framealpha' : 0.5
    }
    axes['s', radii[0]].legend(**legend_args)
    axes['q', radii[0]].legend(**legend_args)

    out = f'{save_dir}/LowMdot_J2_Qrad_Profiles_Grid'
    fig.savefig(f'{out}.png', dpi=dpi)
    fig.savefig(f'{out}.pdf', dpi=dpi)
    print(f'Saved {out}.png/.pdf', flush=True)

def interp_z(q2D, r, theta, r0, zfac, npts=100):
    """
    Cubic interpolation of (r, theta) data onto a uniform cylindrical (R, z)
    grid around R = r0 (as Load_Vertical_Data.load_z_profiles, with z in
    +-zfac r0); returns z/R and the column nearest r0 of each quantity.
    """
    dR    = 0.1 * r0
    R1D   = np.linspace(r0 - dR, r0 + dR, int(npts / 10) + 1)
    z1D   = np.linspace(-zfac * r0, zfac * r0, int(100 * npts * zfac))
    R_uni, Z_uni = np.meshgrid(R1D, z1D)
    idx   = np.argmin(np.abs(R_uni[0, :] - r0))
    R2D   = r[:, None] * np.sin(theta[None, :])
    Z2D   = r[:, None] * np.cos(theta[None, :])
    z_cut = 1.1 * zfac * r0
    mask  = (R2D < 2. * r0) & (R2D > r0 - dR) & (Z2D < z_cut) & (Z2D > -z_cut)
    pts   = (R2D[mask].ravel(), Z2D[mask].ravel())
    out   = {}
    for key, q in q2D.items():
        out[key] = griddata(pts, q[mask].ravel(), (R_uni, Z_uni), method='cubic')[:, idx]
    return z1D / R1D[idx], out

def fixed_mean(averages_dir, start, end):
    """
    Mean-field Maxwell r-phi stress density -sin(theta) <b^r> <b_phi> / 4 pi,
    with <q> = sum_n w_n q_n / sum_n w_n Vol_n over Slices start..end
    (w_n = t_{n+1} - t_n, the last interval repeated).
    """
    files = [f'{averages_dir}/Reduced_Resolution/Slices/Slices_{n}.npz' for n in range(start, end + 1)]
    t     = []
    for f in files:
        with np.load(f) as z:
            t.append(float(z['t']))
    w = np.append(np.diff(t), np.diff(t)[-1])

    br, bphi, vol = 0., 0., 0.
    for wn, f in zip(w, files):
        with np.load(f) as z:
            br    = br   + wn * z['br'].astype(np.float64)
            bphi  = bphi + wn * z['b_phi'].astype(np.float64)
            vol   = vol  + wn * z['Vol'].astype(np.float64)
            theta = z['theta'].astype(np.float64)
    return -np.sin(theta)[None, :] * (br / vol) * (bphi / vol) / (4. * np.pi)

def maxwell_profiles(sim, start, end, mean_start, mean_end, radii, zmax):
    """
    Time-averaged z/R profiles of the Maxwell r-phi stress at each radius,
    normalised by the midplane <P_gas + P_rad>_{phi H} at that radius. The
    total is the stored mean + turbulent stress; the mean is the fixed
    background of Slices mean_start..mean_end times the frame volume, and the
    turbulent part is the total minus the mean.
    """
    averages_dir = f'{cv.user_path}/Averages/{sim}'
    Profile = cv.Profiles()
    Slice   = cv.Slices()
    Stress  = cv.Stresses()
    fnums   = Slice.get_fnums(averages_dir=averages_dir, file_number=-1, start_file=start,
                              end_file=end, reduced=True)
    common  = {'averages_dir' : averages_dir, 'fnums' : fnums, 'reduced' : True}

    stress_keys = ['Trphi_Max_mean', 'Trphi_Max_turb']
    slice_keys  = ['rho', 'Pthm', 'Prad', 'Vol']
    stresses = Stress.load_slices_time_averaged(keys=stress_keys,
                                                vols=dict.fromkeys(stress_keys, False), **common)
    slices   = Slice.load_slices_time_averaged(keys=slice_keys,
                                               vols=dict.fromkeys(slice_keys, False), **common)
    profiles = Profile.load_profiles(keys=['rho', 'Dtheta2', 'Vol', 'r', 'a'], **common)

    r, theta, dx2 = stresses['r'], stresses['theta'], stresses['dx2']
    Vol   = slices['Vol']
    total = stresses['Trphi_Max_mean'] + stresses['Trphi_Max_turb']
    mean  = fixed_mean(averages_dir, mean_start, mean_end) * Vol
    turb  = total - mean

    # Disk band |theta - theta_mid| < asin(H/R) for the midplane pressure
    HoR = np.sqrt(Profile.time_avg('Dtheta2', profiles, fnums=fnums, vol=True))
    th0 = np.asin(HoR)[:len(r)]
    Pgr = slices['Pthm'] + slices['Prad']

    out = {}
    for r0 in radii:
        x, p   = interp_z({'rho' : slices['rho'], 'Vol' : Vol, 'total' : total, 'turb' : turb},
                          r, theta, r0, zmax)
        th_mid = np.acos(x[np.argmax(p['rho'] / p['Vol'])])
        disk   = np.abs(theta[None, :] - th_mid) < th0[:, None]
        idx    = np.argmin(np.abs(r - r0))
        P_mid  = ((Pgr * disk * dx2).sum(-1) / (Vol * disk * dx2).sum(-1))[idx]
        out[r0] = {
            'x'     : x,
            'total' : p['total'] / p['Vol'] / P_mid,
            'turb'  : p['turb']  / p['Vol'] / P_mid
        }
    return out

def phase_HoR(sim, start, end):
    """
    Cold and hot density scale heights: sqrt of the time average of
    Dtheta2_<phase> / Vol_<phase>_prof over Multiphase_Slices start..end
    (w_n = t_{n+1} - t_n, the last interval repeated).
    """
    mp_dir = f'{cv.user_path}/Averages/{sim}/Reduced_Resolution/Multiphase_Slices'
    t   = []
    mom = {'cold' : [], 'hot' : []}
    for n in range(start, end + 1):
        with np.load(f'{mp_dir}/Multiphase_Slices_{n}.npz') as z:
            r = z['r'].astype(np.float64)
            t.append(float(z['t']))
            for ph in mom:
                mom[ph].append(z[f'Dtheta2_{ph}'].astype(np.float64) /
                               z[f'Vol_{ph}_prof'].astype(np.float64))
    w = np.append(np.diff(t), np.diff(t)[-1])
    return r, {ph : np.sqrt(np.average(mom[ph], axis=0, weights=w)) for ph in mom}

def emission_profile(heat_file, r0, zmax, norm):
    """z/R profiles of qrad / Vol and qrad_cor / Vol at R = r0, in Rg^3 / L_Edd."""
    with np.load(heat_file) as z:
        r     = z['r'].astype(np.float64)
        theta = z['theta'].astype(np.float64)
        q2D   = {
            'q'  : z['qrad'].astype(np.float64),
            'qc' : z['qrad_cor'].astype(np.float64),
            'V'  : z['Vol'].astype(np.float64)
        }
    x, p = interp_z(q2D, r, theta, r0, zmax)
    return x, p['q'] / p['V'] * norm, p['qc'] / p['V'] * norm

def style_profile(ax, r0, zmax, ylim, HoR, r_h):
    """Hot (light) and cold (dark) H/R shading, axes, grid and radius label."""
    i = np.argmin(np.abs(r_h - r0))
    for ph, shade in (('hot', '0.85'), ('cold', '0.65')):
        zr = np.tan(HoR[ph][i])
        ax.axvspan(-zr, zr, color=shade, alpha=0.5, lw=0, zorder=0)
    ax.set_yscale('log')
    ax.set_ylim(ylim)
    ax.set_xlim(-zmax, zmax)
    ax.set_xticks([-0.5, 0., 0.5])
    ax.xaxis.set_minor_locator(FixedLocator([-0.25, 0.25]))
    cv.grid(ax, alpha=0.2, color='black')
    ax.grid(which='minor', axis='x', alpha=0.2, color='black')
    ax.tick_params(labelsize=TICK_FS)
    ax.text(0.95, 0.92, r'$r = %g \: R_g$' % r0, transform=ax.transAxes,
            ha='right', va='center', fontsize=FS + 10)
    ax.set_xlabel(r'$z/R$', fontsize=LAB_FS)

def fill_pole(q, theta, theta_mask):
    """J^2 within theta_mask of either pole set to its value at the first theta cell outside."""
    q      = q.copy()
    inside = np.where((theta >= theta_mask) & (theta <= np.pi - theta_mask))[0]
    j0, j1 = inside[0], inside[-1]
    q[:, :j0]     = q[:, j0:j0 + 1]
    q[:, j1 + 1:] = q[:, j1:j1 + 1]
    return q

def calc_J2_amr(PS, iphi):
    """
    J^2 = J_perp . J_perp (J projected perpendicular to u) in the phi plane
    iphi, with the derivatives taken on the true AMR cell spacing (refinement
    levels in x1, x2, x3; the read starts at global phi index k_min).
    """
    H    = PS.H
    c    = PS.c
    uu   = H.data['uu']
    gcov = H.grid['gcov']
    J    = PS.Field.calc_J(uu, H.data['B'], gcov, H.grid['gdet'], Rg=PS.Rg, amr=H.amr,
                           level_x1=H.grid['level_x1'],
                           level_x2=H.grid['level_x2'],
                           level_x3=H.grid['level_x3'], offset_x3=H.block_info['k_min'],
                           lowres1=H.lowres1, lowres2=H.lowres2, lowres3=H.lowres3)
    uu_cov = ana.Tools.contract_vector(uu, gcov, cpp=True)
    delta  = np.eye(4, dtype=uu.dtype).reshape(4, 4, *([1] * (uu.ndim - 1)))
    h      = delta + np.einsum('i...,j...->ij...', uu / c, uu_cov / c)
    J_perp = ana.Tools.contract_vector(J, h, cpp=True)
    return ana.Tools.dot(J_perp, J_perp, gcov)[0, :, :, iphi]

def read_j2(j2_sim, file_num, x_max, lowres, phi_blk, pole_deg, MBH):
    """
    J^2 and the jet (ion fraction < 0.5) at phi index 0 (right) and nphi/2
    (left) of a full-resolution dump. Each read covers the phi block of
    phi_block cells containing the plotted index, plus one cell on each side.
    """
    data_dir    = cv.get_data_dir(j2_sim, False, False)
    read_args_r = {
        'cgs_grid'   : True,
        'cgs_data'   : True,
        'coords1D'   : True,
        'MBH'        : MBH,
        'lowres1'    : lowres,
        'lowres2'    : lowres,
        'lowres3'    : lowres,
        'r_max'      : np.sqrt(2.) * x_max,
        'resolution' : 1,
        'k_min'      : 0,
        'k_max'      : 1
    }
    read_args_l = read_args_r.copy()

    H0 = hr.Read(data_dir, **{k : v for k, v in read_args_r.items() if k not in ('k_min', 'k_max')})
    H0.read_params(file_num)
    nphi = int(H0.params['nb3'] * H0.params['bs3'] * H0.upscalex3 / H0.lowres3)
    kr   = 0
    kl   = np.mod(kr + int(nphi / 2), nphi)
    for args, k in ((read_args_r, kr), (read_args_l, kl)):
        blk_start     = k - np.mod(k, phi_blk)
        args['k_min'] = int(max(blk_start - 1, 0))
        args['k_max'] = int(min(blk_start + phi_blk + 1, nphi))
    ir = kr - read_args_r['k_min']
    il = kl - read_args_l['k_min']

    PS_r   = cv.Phi_Slice(data_dir, file_num, **read_args_r)
    PS_l   = cv.Phi_Slice(data_dir, file_num, **read_args_l)
    R, Z   = PS_r.calc_RZ(ir)
    R['l'] = -R['r']
    th     = PS_r.th[0, 0, :, 0]
    th_cut = np.radians(pole_deg)
    J2  = {
        'r' : fill_pole(calc_J2_amr(PS_r, ir), th, th_cut),
        'l' : fill_pole(calc_J2_amr(PS_l, il), th, th_cut)
    }
    jet = {
        'r' : PS_r.calc_ion_fraction(ir) < 0.5,
        'l' : PS_l.calc_ion_fraction(il) < 0.5
    }
    print(f"J2: dump {file_num}, t = {float(PS_r.H.params['t']):.2f}", flush=True)
    return {'R' : R, 'Z' : Z, 'J2' : J2, 'jet' : jet, 'r' : PS_r.r, 'theta' : PS_r.th,
            'phi' : PS_r.phi, 'a' : PS_r.H.params['a']}

def clean_ratio(ratio, level, sigma, min_cells):
    """
    Jet ratio for contouring only: Gaussian smoothing (sigma cells) over the
    defined cells, then regions above and below the level smaller than
    min_cells are flipped.
    """
    ratio = ratio.copy()
    valid = np.isfinite(ratio)
    w     = valid.astype(np.float64)
    num   = ndi.gaussian_filter(np.where(valid, ratio, 0.), sigma)
    den   = ndi.gaussian_filter(w, sigma)
    ratio = np.where(valid & (den > 0.), num / np.where(den > 0., den, 1.), np.nan)
    for above in (True, False):
        mask   = valid & ((ratio > level) if above else (ratio <= level))
        lab, n = ndi.label(mask)
        sizes  = ndi.sum(mask, lab, range(1, n + 1))
        small  = np.isin(lab, np.where(sizes < min_cells)[0] + 1)
        ratio[small] = 0. if above else 1.
    return ratio

def load_qrad(heat_file, norm, x_max, stride, jet_sigma, jet_min):
    """
    qrad / Vol and qrad_cor / Vol of one Heating_Slices frame in Rg^3 / L_Edd,
    and the jet fraction qrad_jet / qrad (defined where qrad > JET_FLOOR of its
    maximum). Every stride-th cell in r and theta is plotted.
    """
    with np.load(heat_file) as z:
        r     = z['r'].astype(np.float64)
        theta = z['theta'].astype(np.float64)
        q     = z['qrad'].astype(np.float64)
        qc    = z['qrad_cor'].astype(np.float64)
        qj    = z['qrad_jet'].astype(np.float64)
        vol   = z['Vol'].astype(np.float64)
        a     = float(np.ravel(z['a'])[0])
        phi   = np.atleast_1d(z['phi']).ravel()

    # Cells with no emission (<= 0) are drawn below the colour range
    Q = q  / vol * norm
    C = qc / vol * norm
    Q[Q <= 0.] = 1.e-13
    C[C <= 0.] = 1.e-13
    ratio = clean_ratio(qj / np.where(q > JET_FLOOR * np.amax(q), q, np.nan), JET_LEVEL, jet_sigma, jet_min)

    nr = np.searchsorted(r, np.sqrt(2.) * x_max) + 1
    ir = slice(0, nr, stride)
    it = slice(0, None, stride)
    r, theta = r[ir], theta[it]
    return {'r' : r, 'theta' : theta, 'phi' : phi, 'a' : a,
            'R' : r[:, None] * np.sin(theta)[None, :], 'Z' : r[:, None] * np.cos(theta)[None, :],
            'Q' : Q[ir, it], 'C' : C[ir, it], 'ratio' : ratio[ir, it]}

def box_options():
    box  = dict(facecolor='black', alpha=0.45, edgecolor='0.7', boxstyle='round,pad=0.4')
    lopt = dict(ha='left',  va='center', color='white', bbox=box)
    ropt = dict(ha='right', va='center', color='white', bbox=box)
    return lopt, ropt

def outline_inset(ins, glow=True):
    """Thin white outline of an inset with a soft glow on the outside only."""
    for spine in ins.spines.values():
        spine.set_edgecolor('white')
        spine.set_linewidth(INSET_LW)
    if glow:
        for w, alpha in INSET_GLOW:
            ins.add_patch(patches.Rectangle(
                (0, 0), 1, 1, transform=ins.transAxes, fill=False,
                edgecolor='white', linewidth=INSET_LW + w, alpha=alpha,
                zorder=-10, clip_on=False))

def finish_inset(ax, ins, rH):
    """Inset range, white ticks, horizon, outline, and the dashed box on the main panel."""
    ins.set_xlim(INSET_X)
    ins.set_ylim(-INSET_Z, INSET_Z)
    ins.set_aspect('equal')
    ins.tick_params(colors='white', labelsize=FS - 8)
    ins.set_xlabel('')
    ins.set_ylabel('')
    ins.add_patch(patches.Circle((0, 0), rH, color='k', zorder=3))
    outline_inset(ins)
    ax.add_patch(patches.Rectangle(
        (INSET_X[0], -INSET_Z), INSET_X[1] - INSET_X[0], 2. * INSET_Z, fill=False,
        linestyle='--', linewidth=2, edgecolor='white', zorder=4))

def plot_j2_panel(fig, ax, Cart, d, rH, x_max):
    """J^2 with the jet faded and the inset at the bottom right."""
    lopt, ropt = box_options()
    plt_args = {
        'log'      : True,
        'lim'      : [1.e0, 1.e8],
        'cmap'     : cmr.torch,
        'FS'       : FS,
        'fix_pole' : 'constant',
        'extend'   : 'both',
        'X'        : d['R'],
        'Z'        : d['Z'],
        'D'        : d['J2'],
        'r'        : d['r'],
        'theta'    : d['theta'],
        'phi'      : d['phi']
    }
    Cart.plot_xz(fig, ax, alpha_mask=d['jet'], alpha=0.1, **plt_args)

    ins = ax.inset_axes([0.55, -0.04, 0.40, 0.40])
    Cart.plot_xz(fig, ins, alpha_mask=d['jet'], alpha=0.02, nocbar=True, **plt_args)
    finish_inset(ax, ins, rH)

    ax.set_xlim([-x_max, x_max])
    ax.set_ylim([-x_max, x_max])
    ax.set_aspect('equal')
    ax.set_xlabel(r'$R \: (R_g)$', fontsize=FS)
    ax.set_ylabel(r'$z \: (R_g)$', fontsize=FS)
    ax.text(0.95, 0.90, r'$J^2$', fontsize=FS + 12, transform=ax.transAxes, **ropt)
    ax.add_patch(patches.Circle((0, 0), rH, color='k', zorder=3))

def plot_mirror_panel(fig, ax, Cart, d, rH, x_max, lim_min, lim_max):
    """Total (left) | corona (right) emission with the jet boundary, inset at the top right."""
    lopt, ropt = box_options()
    jet = {
        'quantities' : [d['ratio']],
        'levels'     : [JET_LEVEL],
        'colors'     : ['white'],
        'linewidths' : [JET_LW]
    }
    plt_args = {
        'X'              : {'r' : d['R'], 'l' : -d['R']},
        'Z'              : {'r' : d['Z'], 'l' : d['Z']},
        'Dl'             : {'l' : d['Q'], 'r' : d['Q']},
        'Dr'             : {'l' : d['C'], 'r' : d['C']},
        'cmaps'          : [cmr.torch, cmr.torch],
        'FS'             : FS,
        'lim_left'       : [lim_min, lim_max],
        'lim_right'      : [lim_min, lim_max],
        'log_left'       : True,
        'log_right'      : True,
        'extend_left'    : 'both',
        'extend_right'   : 'both',
        'r'              : d['r'],
        'theta'          : d['theta'],
        'phi'            : d['phi'],
        'fix_pole'       : 'constant',
        'nocbar'         : True,
        'contours_left'  : jet,
        'contours_right' : jet
    }
    im, _, _ = Cart.plot_xz_mirror(fig, ax, **plt_args)
    Cart.standard_cbar(fig, ax, im['r'], FS, extend='both')

    ax.set_xlim([-x_max, x_max])
    ax.set_ylim([-x_max, x_max])
    ax.set_aspect('equal')
    ax.set_xlabel(r'$R \: (R_g)$', fontsize=FS)
    ax.set_ylabel(r'$z \: (R_g)$', fontsize=FS)
    ax.text(0.05, 0.10, r'$\rm{Total}$',  fontsize=FS + 12, transform=ax.transAxes, **lopt)
    ax.text(0.95, 0.10, r'$\rm{Corona}$', fontsize=FS + 12, transform=ax.transAxes, **ropt)
    ax.text(0.05, 0.90, r'$\langle G_t \rangle_{\varphi} \: R_g^3 / L_{\rm Edd}$',
            fontsize=FS + 4, transform=ax.transAxes, **lopt)
    ax.add_patch(patches.Circle((0, 0), rH, color='k', zorder=3))

    ins = ax.inset_axes([0.55, 0.64, 0.40, 0.40])
    Cart.plot_xz_mirror(fig, ins, **plt_args)
    finish_inset(ax, ins, rH)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
                        description="""Figure 5: J^2 and emission maps with stress and emission z/R profiles.""")
    parser.add_argument('--sim', type=str, required=False, default='Transition_XRB_LowMdot_SANE_HiRes',
                        help = """simulation for the stress profiles and the H/R shading""")
    parser.add_argument('--start', type=int, required=False, default=7912,
                        help = """first reduced frame of the stress average""")
    parser.add_argument('--end', type=int, required=False, default=7918,
                        help = """last reduced frame of the stress average""")
    parser.add_argument('--mean_start', type=int, required=False, default=7878,
                        help = """first reduced frame of the mean-field background""")
    parser.add_argument('--mean_end', type=int, required=False, default=7918,
                        help = """last reduced frame of the mean-field background""")
    parser.add_argument('--tracer_sim', type=str, required=False, default='LowMdot_SANE_HiRes_Tracer',
                        help = """simulation for the emission (Heating_Slices)""")
    parser.add_argument('--qrad_file', type=int, required=False, default=7873,
                        help = """reduced frame of the emission""")
    parser.add_argument('--j2_sim', type=str, required=False, default='Transition_XRB_LowMdot_SANE_HiRes_Tracer',
                        help = """data directory of the full-resolution dump for J^2""")
    parser.add_argument('--j2_file', type=int, required=False, default=1969,
                        help = """full-resolution dump for J^2""")
    parser.add_argument('--lowres', type=int, required=False, default=1,
                        help = """downsampling of the J^2 read in all three directions""")
    parser.add_argument('--phi_block', type=int, required=False, default=64,
                        help = """phi cells of the block containing each plotted phi index""")
    parser.add_argument('--pole_mask_deg', type=float, required=False, default=2.,
                        help = """J^2 within this angle of either pole takes the value just outside it""")
    parser.add_argument('--radii', type=float, nargs=2, required=False, default=[6., 10.],
                        help = """profile radii in Rg""")
    parser.add_argument('--zmax', type=float, required=False, default=0.6,
                        help = """profile range in z/R""")
    parser.add_argument('--slim', type=float, nargs=2, required=False, default=[5.e-2, 1.],
                        help = """stress profile y limits""")
    parser.add_argument('--qlim', type=float, nargs=2, required=False, default=[5.e-8, 2.e-5],
                        help = """emission profile y limits""")
    parser.add_argument('--x_max', type=float, required=False, default=15.,
                        help = """map half-width in Rg""")
    parser.add_argument('--stride', type=int, required=False, default=2,
                        help = """plot every stride-th cell of the emission map in r and theta""")
    parser.add_argument('--lim_min', type=float, required=False, default=1.e-8,
                        help = """lower colour limit of the emission map""")
    parser.add_argument('--lim_max', type=float, required=False, default=1.e-3,
                        help = """upper colour limit of the emission map""")
    parser.add_argument('--jet_smooth', type=float, required=False, default=3.,
                        help = """Gaussian sigma (cells) of the jet-contour smoothing""")
    parser.add_argument('--jet_min_cells', type=int, required=False, default=5000,
                        help = """jet-contour regions smaller than this many cells are removed""")
    parser.add_argument('--MBH', type=float, required=False, default=10.,
                        help = """black hole mass in Msun""")
    parser.add_argument('--dpi', type=int, required=False, default=300,
                        help = """dpi of the saved figure""")
    parser.add_argument('--save_dir', type=str, required=False, default=f'{cv.user_path}/PDF',
                        help = """output directory""")
    args = parser.parse_args()
    main(**vars(args))
