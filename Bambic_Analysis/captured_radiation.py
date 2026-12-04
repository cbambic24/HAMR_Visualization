"""
Capture fraction chi(r, theta) by sparse linear solve.

An Eulerian alternative to tracing streamlines one at a time: here every
cell is answered at once.

WHAT IS BEING SOLVED
--------------------
chi(x) is the fraction of radiation created at x that ends up crossing the
horizon.  In M1 there is one flux direction per cell, so everything at x
leaves along the same streamline and shares its fate; chi is therefore
constant along streamlines,

    Fhat . grad(chi) = 0,     chi = 1 on the horizon, chi = 0 at r_out.

The source term drops out.  Writing the same statement conservatively for
the captured sub-population, div(chi F) = chi G_t, and expanding it gives
chi div(F) + F . grad(chi) = chi G_t; since div(F) = G_t the source cancels
identically.  chi is a *ratio*, so emission changes how much radiation
exists at a point, not where a packet born there ends up.

DISCRETISATION
--------------
Per cell, chi is the flux-weighted average of its DOWNSTREAM neighbours:

    chi_i = sum_{outgoing faces} w_ij chi_j / sum_{outgoing faces} w_ij,
    w_ij  = |F . dA| on that face.

Each row is local, but the solve chains the rows together, and that chain
is the streamline.  Where the flow is grid-aligned the row degenerates to
chi_i = chi_{i+1} -- literally copying the downstream value -- and the
scheme is exact.  Numerical diffusion appears only where the flow is
oblique to the grid, because then a cell has two outgoing faces and
averages two neighbours lying on slightly different streamlines.

The true chi is an indicator function (0 or 1) everywhere except on the
measure-zero separatrix.  Intermediate values returned here mark the
separatrix smeared by that diffusion.  They are numerics, not physics --
do not read chi = 0.4 as "40% of this radiation is captured".

Timing on real data (Thin_RAD_MAD_HiRes3, Slices_30400, 2430 x 1728 =
4.2M cells): assemble 1.0 s, spsolve 44 s, 4.6 GB peak.
"""
import sys
import os
import argparse
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import breadth_first_order
file_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{file_dir}')
asys_path = os.path.join(os.path.dirname(file_dir), "Analyze_HAMR_Data")
sys.path.insert(0, f'{asys_path}')
import compute_variables as cv
from mpi4py import MPI
import time as timeit

CHI_HORIZON = 1.0    # radiation crossing the inner face is captured
NOFLUX      = None   # sentinel for a reflecting (polar axis) boundary

def main(**kwargs):
    sim        = kwargs.get('sim')
    start_file = int(kwargs.get('start_file'))
    end_file   = int(kwargs.get('end_file'))
    stride     = kwargs.get('stride')
    reduced    = kwargs.get('reduced')
    overwrite  = kwargs.get('overwrite')
    solve_rmax = kwargs.get('solve_r_max')
    save_chi   = kwargs.get('save_chi')
    chi_cut    = kwargs.get('chi_cut')

    averages_dir = f'{cv.user_path}/Averages/{sim}'
    save_dir = cv.get_save_dir(sim, 'Averages', 'Capture_Fraction',
                               reduced=reduced)

    keys = ['R_tR', 'R_tz', 'Vol']

    # Ensure that nodes don't all attempt to make directory at same time
    timeit.sleep(np.random.rand())
    os.makedirs(save_dir, exist_ok=True)

    file_list = list(range(start_file, end_file + 1))
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    Slice = cv.Slices()

    file_list_args = {
        'file_list' : file_list,
        'size'      : size,
        'rank'      : rank,
        'data_dir'  : averages_dir,
        'file_type' : 'Slices',
        'stride'    : stride,
        'reduced'   : reduced
    }

    file_list_local = cv.get_file_list_local(**file_list_args)
    if not overwrite:
        existing = cv.get_file_list_local(file_list_local, 1, 0, averages_dir,
                                          file_type='Capture_Fraction',
                                          reduced=reduced)
        existing_set = set(existing)
        file_list_local = [f for f in file_list_local if f not in existing_set]

    slice_args = {'averages_dir': averages_dir, 'reduced': reduced}

    for file_num in file_list_local:
        fnum_str = f'{file_num}'
        slice_args['fnums'] = [file_num]
        slice_args['keys']  = keys + ['r', 'theta', 'a']
        slices = Slice.load_slices(**slice_args)[fnum_str]

        r   = np.asarray(slices['r'],     dtype=np.float64)
        th  = np.asarray(slices['theta'], dtype=np.float64)
        Vol = np.asarray(slices['Vol'],   dtype=np.float64)

        # Radiation flux in the poloidal plane, cylindrical (R, z) -> orthonormal spherical (r, theta)
        F_R  = -np.asarray(slices['R_tR'], dtype=np.float64) / Vol
        F_z  = -np.asarray(slices['R_tz'], dtype=np.float64) / Vol
        F_r  = F_R * np.sin(th)[None, :] + F_z * np.cos(th)[None, :]
        F_th = F_R * np.cos(th)[None, :] - F_z * np.sin(th)[None, :]

        # Optional crop of the SOLVE domain, in r only -- the polar axis
        # is a natural no-flux boundary, so cropping theta would replace
        # it with an artificial one and contaminate the interior.
        if solve_rmax is not None:
            i_max = int(np.searchsorted(r, solve_rmax))
            r     = r[:i_max]
            F_r, F_th, Vol = F_r[:i_max], F_th[:i_max], Vol[:i_max]

        chi, info = solve_capture_fraction(r, th, F_r, F_th, **kwargs)

        mask = report_mask(r, th, **kwargs)
        V_tot, V_cap, sweep = captured_volume(chi, Vol, mask)

        save_dict = {
            'r'          : r.astype(np.float32),
            'theta'      : th.astype(np.float32),
            'V_total'    : V_tot,
            'V_captured' : V_cap,
            'V_threshold': sweep,
            'r_report'   : kwargs.get('r_report'),
            'chi_outer'  : kwargs.get('chi_outer'),
            'solve_r_max': solve_rmax,
            'info'       : info,
            'chi_cut'    : chi_cut,
            'done'       : True
        }
        # Boolean capture mask at the chosen threshold.  chi is the primary
        # product and the mask is derivable from it, but the mask is what
        # gets used downstream, so store it explicitly with the threshold
        # it came from rather than leaving that choice to load time.
        save_dict['mask']      = (chi >= chi_cut)
        save_dict['trapped']   = info['trapped']
        save_dict['n_trapped'] = info['n_trapped']
        if save_chi:
            save_dict['chi'] = chi.astype(np.float32)

        np.savez_compressed(save_dir + f'/Capture_Fraction_{fnum_str}',
                            **{k: np.asarray(v, dtype=object) if isinstance(v, dict)
                               else v for k, v in save_dict.items()})

        print(f"file {file_num}: V_cap/V_tot = {V_cap / V_tot:.4f}  "
              f"masked {np.mean(save_dict['mask']):.2%} of cells  "
              f"(assemble {info['assemble_time']:.1f}s, "
              f"solve {info['solve_time']:.1f}s, "
              f"smeared {info['smeared']:.2%}, sinks {info['n_sink']}, "
              f"trapped {info['n_trapped']})",
              flush=True)


def _faces(r, th):
    """
    Face coordinates and areas for the (r, theta) product grid.

    Areas carry the 2*pi from the phi integral only as a common factor,
    which cancels in the flux-weighted ratio, so it is dropped:

        A_r  (radial face)  = r_f^2 sin(theta) dtheta
        A_th (theta face)   = r dr sin(theta_f)
    """
    dr, dth = np.gradient(r), np.gradient(th)
    r_f  = np.concatenate(([r[0]  - dr[0] / 2.],
                           0.5 * (r[1:] + r[:-1]),
                           [r[-1] + dr[-1] / 2.]))
    th_f = np.concatenate(([th[0]  - dth[0] / 2.],
                           0.5 * (th[1:] + th[:-1]),
                           [th[-1] + dth[-1] / 2.]))
    A_r  = r_f[:, None]**2 * (np.sin(th) * dth)[None, :]   # (nr+1, nth)
    A_th = (r * dr)[:, None] * np.sin(th_f)[None, :]       # (nr, nth+1)
    return A_r, A_th


def assemble_capture_system(r, th, F_r, F_th, **kwargs):
    """
    Build the sparse system for chi.

    Row i reads  (sum_out w) chi_i  -  sum_out w chi_j  =  sum_bc w chi_bc,
    which is diagonally dominant with non-positive off-diagonals -- an
    M-matrix, so the solution is bounded in [0, 1].

    Returns (A, b, n_sink).
    """
    chi_outer = kwargs.get('chi_outer', 0.0)
    chi_theta = kwargs.get('chi_theta', NOFLUX)

    nr, nth = r.size, th.size
    N       = nr * nth
    K       = np.arange(N).reshape(nr, nth)

    A_r, A_th = _faces(r, th)

    # Face-centred flux components: average the two adjacent cells, and
    # fall back to the cell value on the domain edge.
    Fr_f = np.empty((nr + 1, nth))
    Fr_f[1:-1] = 0.5 * (F_r[1:] + F_r[:-1])
    Fr_f[0], Fr_f[-1] = F_r[0], F_r[-1]

    Ft_f = np.empty((nr, nth + 1))
    Ft_f[:, 1:-1] = 0.5 * (F_th[:, 1:] + F_th[:, :-1])
    Ft_f[:, 0], Ft_f[:, -1] = F_th[:, 0], F_th[:, -1]

    # Four faces per cell, each as (outward-signed flux, neighbour id,
    # boundary chi).  neighbour id < 0 marks a domain boundary; the
    # boundary array is only read there.
    NB = -1
    faces = []

    # +r face: outward is increasing r.  Leaving the outer edge = escape.
    nb = np.full((nr, nth), NB); nb[:-1, :] = K[1:, :]
    bc = np.zeros((nr, nth));    bc[-1, :]  = chi_outer
    faces.append((Fr_f[1:, :] * A_r[1:, :], nb, bc, True))

    # -r face: outward is decreasing r.  Leaving the inner edge = captured.
    nb = np.full((nr, nth), NB); nb[1:, :] = K[:-1, :]
    bc = np.zeros((nr, nth));    bc[0, :]  = CHI_HORIZON
    faces.append((-Fr_f[:-1, :] * A_r[:-1, :], nb, bc, True))

    # +/- theta faces.  With the full theta range these edges are the
    # polar axis, where sin(theta_f) -> 0 kills the area anyway; treating
    # them as reflecting (chi_theta = NOFLUX) is the physical choice.  If
    # the solve domain is cropped in theta they are open boundaries and a
    # value must be supplied.
    open_th = chi_theta is not NOFLUX
    val_th  = chi_theta if open_th else 0.0

    nb = np.full((nr, nth), NB); nb[:, :-1] = K[:, 1:]
    bc = np.zeros((nr, nth));    bc[:, -1]  = val_th
    faces.append((Ft_f[:, 1:] * A_th[:, 1:], nb, bc, open_th))

    nb = np.full((nr, nth), NB); nb[:, 1:] = K[:, :-1]
    bc = np.zeros((nr, nth));    bc[:, 0]  = val_th
    faces.append((-Ft_f[:, :-1] * A_th[:, :-1], nb, bc, open_th))

    tot  = np.zeros((nr, nth))
    b    = np.zeros((nr, nth))
    rows, cols, vals = [], [], []

    for w, nb, bc, bc_active in faces:
        out = w > 0.                      # only downstream faces matter
        interior = out & (nb >= 0)
        boundary = out & (nb < 0)
        # A closed boundary contributes no outflow at all, so it must not
        # enter the normalisation either.
        tot += np.where(interior | (boundary & bc_active), w, 0.)
        if bc_active:
            b += np.where(boundary, w * bc, 0.)
        rows.append(K[interior])
        cols.append(nb[interior])
        vals.append(-w[interior])

    # A cell with no outflow has an empty row.  div(F) = G_t > 0 should
    # forbid this, so any occurrence is worth reporting rather than hiding.
    sink = tot <= 0.
    n_sink = int(np.count_nonzero(sink))
    tot = np.where(sink, 1.0, tot)

    rows.append(K.ravel())
    cols.append(K.ravel())
    vals.append(tot.ravel())

    A = sp.csr_matrix(
        (np.concatenate([v.ravel() for v in vals]),
         (np.concatenate([x.ravel() for x in rows]),
          np.concatenate([x.ravel() for x in cols]))), shape=(N, N))
    return A, b.ravel(), n_sink


def find_trapped_cells(A, **kwargs):
    """
    Cells that cannot reach any boundary by following the flux downstream.

    div(F) = G_t > 0 does NOT rule these out.  A group of cells can have
    plenty of outflow and still route all of it around a closed loop --
    a circulation vortex in the radiation flux.  Such a group has exactly
    zero row sum, so its block of A is singular and spsolve fails for the
    ENTIRE domain: 211 trapped cells out of 1,049,760 returned all-NaN on
    Thin_RAD_TOR_HiRes dump 8200.  MAD and SANE happen to have none, which
    is why this only shows up on the toroidal run.

    Returns a boolean array, True where the cell is trapped.
    """
    tol  = kwargs.get('reach_tol', 1.e-14)
    N    = A.shape[0]
    diag = np.abs(A.diagonal())
    # A strictly dominant row is one with an outgoing face onto a boundary.
    at_bnd = np.asarray(A.sum(axis=1)).ravel() > tol * np.maximum(diag, 1.)

    off = A.copy()
    off.setdiag(0.)
    off.eliminate_zeros()
    off = off.tocoo()

    # Node N is a virtual sink collecting every boundary-connected cell;
    # walking the transposed graph from it marks everything that can still
    # get out.
    bnd  = np.flatnonzero(at_bnd)
    rows = np.concatenate([off.row, bnd])
    cols = np.concatenate([off.col, np.full(bnd.size, N)])
    G    = sp.csr_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)),
                         shape=(N + 1, N + 1))
    order = breadth_first_order(G.T.tocsr(), N, directed=True,
                                return_predecessors=False)
    reach = np.zeros(N + 1, dtype=bool)
    reach[order] = True
    return ~reach[:N]


def solve_capture_fraction(r, th, F_r, F_th, **kwargs):
    """Assemble and solve; returns (chi, info)."""
    t0 = timeit.time()
    A, b, n_sink = assemble_capture_system(r, th, F_r, F_th, **kwargs)

    # Pin trapped cells to chi = 0 so the singular block cannot poison the
    # solve.  Cells that feed a trapped region are themselves unreachable,
    # so the set is closed and the surviving system is solved exactly --
    # this is not a global regularisation.
    trapped   = find_trapped_cells(A, **kwargs)
    n_trapped = int(trapped.sum())
    if n_trapped:
        keep = (~trapped).astype(np.float64)
        A = sp.diags(keep) @ A + sp.diags(trapped.astype(np.float64))
        b = b * keep
        ij = np.argwhere(trapped.reshape(r.size, th.size))
        print(f"  WARNING: {n_trapped} trapped cells "
              f"({n_trapped / trapped.size:.4%}) in closed flux loops -- "
              f"pinned to chi=0. r {r[ij[:, 0]].min():.3f}..{r[ij[:, 0]].max():.3f}, "
              f"theta/pi {th[ij[:, 1]].min() / np.pi:.3f}.."
              f"{th[ij[:, 1]].max() / np.pi:.3f}", flush=True)
    t1 = timeit.time()

    chi = spla.spsolve(A, b).reshape(r.size, th.size)
    t2 = timeit.time()

    if not np.all(np.isfinite(chi)):
        raise RuntimeError(
            f"spsolve returned {np.count_nonzero(~np.isfinite(chi))} "
            f"non-finite values; the system is still singular after pinning "
            f"{n_trapped} trapped cells.")

    # An M-matrix cannot produce values outside [0, 1]; clip only to
    # absorb round-off, and report if anything strayed further.
    stray = float(max(0., -chi.min(), chi.max() - 1.))
    chi = np.clip(chi, 0., 1.)

    info = {
        'n_sink'        : n_sink,
        'n_trapped'     : n_trapped,
        'stray'         : stray,
        'assemble_time' : t1 - t0,
        'solve_time'    : t2 - t1,
        'smeared'       : float(np.mean((chi > 0.01) & (chi < 0.99))),
        'trapped'       : trapped.reshape(r.size, th.size),
    }
    return chi, info


def report_mask(r, th, **kwargs):
    """
    Region the reported volumes are integrated over: r <= r_report, at all
    theta.

    This is deliberately separate from the solve domain: chi_i depends on
    what lies DOWNSTREAM of cell i, so shrinking the solve domain changes
    the answer inside it, while shrinking the reported region does not.
    """
    r_report = kwargs.get('r_report')
    return np.broadcast_to((r <= r_report)[:, None], (r.size, th.size))


def captured_volume(chi, Vol, mask, **kwargs):
    """
    Captured volume and a threshold sweep.

    For an integral, use chi directly: it is already the correctly
    weighted fraction, so sum(chi * Vol) is the estimator.  Thresholding
    first is a *different* and slightly worse estimator -- reserve
    thresholds for masking and plots, which is what the sweep quantifies.
    """
    V_tot = float(np.sum(Vol[mask]))
    V_cap = float(np.sum((chi * Vol)[mask]))
    sweep = {f'{t:.1f}': float(np.sum(Vol[mask & (chi >= t)]))
             for t in np.arange(0.1, 1.0, 0.1)}
    return V_tot, V_cap, sweep


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
                        description="""Capture fraction chi(r, theta) by
                        sparse linear solve.""")
    parser.add_argument('sim', type=str, help="""simulation name""")
    parser.add_argument('start_file', type=int, help="""dump number
                        of start file""")
    parser.add_argument('end_file', type=int, help="""dump number
                        of end file""")
    parser.add_argument('--stride', type=int, default=1, required=False,
                        help="""downsampling parameter in dump number""")
    parser.add_argument('--r_report', type=float, default=6., required=False,
                        help="""integrate the reported volumes over r <= this,
                        at all theta (default: 6).  Reporting region only --
                        does not affect the solve.""")
    parser.add_argument('--solve_r_max', type=float, default=None,
                        required=False,
                        help="""optionally crop the SOLVE domain in r, to
                        trade accuracy for speed.  Default is the full grid
                        (~45 s at 2430x1728).  Cropping makes the outer face
                        artificial -- bracket it with --chi_outer 0 and 1.""")
    parser.add_argument('--chi_cut', type=float, default=0.5, required=False,
                        help="""chi threshold written into the boolean 'mask'
                        array. The true chi is binary except on the smeared
                        separatrix, so 0.5 is the natural cut and the answer
                        is insensitive to it (default: 0.5)""")
    parser.add_argument('--chi_outer', type=float, default=0., required=False,
                        help="""chi imposed on radiation leaving the outer
                        radial face; 0 treats it as escaped (default: 0)""")
    parser.add_argument('--no-save_chi', dest='save_chi',
                        action='store_false',
                        help="""skip saving the full chi array and keep only
                        the integrated numbers""")
    parser.add_argument('--reduced', action='store_true', required=False,
                        help="""boolean to determine if extraction should be
                        done on reduced data.""")
    parser.add_argument('--overwrite', action=argparse.BooleanOptionalAction,
                        default=True,
                        help="""boolean to determine if existing file should
                        be overwritten.""")
    parser.set_defaults(save_chi=True)
    args = parser.parse_args()
    main(**vars(args))
