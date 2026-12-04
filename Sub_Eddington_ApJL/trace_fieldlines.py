import sys
import os
import math
import argparse
import numpy as np
from numba import njit
file_dir  = os.path.dirname(os.path.abspath(__file__))
read_path = os.path.join(file_dir, '..', 'Read_HAMR_Data')
run_path  = os.path.join(file_dir, '..', '..', 'RUN')
sys.path.insert(0, f'{read_path}')
sys.path.insert(0, f'{run_path}')
import hamr_read as hr

"""
Magnetic field lines of one H-AMR dump for the 3D volume render (Figure 1 of
the Sub-Eddington ApJL).

n_seeds seeds on the horizon at seed_elevation degrees above the midplane
(equally spaced in azimuth, the first at seed_phi0) are integrated along B^i
with RK4 (trilinear interpolation of B^i in (ln r, x2, phi)), directed outward
at the seed, until the line leaves r_out. B^i is held in memory only; the
output is the line set (a few hundred kB) in one npz file, read by
render_volume_density.py and figure1_thin_sane.py.

Figure 1 commands (one hemisphere per run; full-resolution dumps, B^i read at
lowres 2):

    python trace_fieldlines.py --data_dir <DATA>/Transition_XRB_LowMdot_SANE_HiRes \\
        --file_num 1980 --lowres 2 --r_out 55 --n_seeds 8 --seed_elevation 20 \\
        --seed_phi0 0 --output Fieldlines_1980_north_lowres2.npz
    python trace_fieldlines.py ... --seed_elevation -20 \\
        --output Fieldlines_1980_south_lowres2.npz

Requires numpy, numba and the H-AMR reader (Read_HAMR_Data).
"""

def main(**kwargs):
    data_dir       = kwargs.get('data_dir')
    reduced        = kwargs.get('reduced')
    file_num       = int(kwargs.get('file_num'))
    lowres         = kwargs.get('lowres')
    r_out          = kwargs.get('r_out')
    n_seeds        = kwargs.get('n_seeds')
    seed_elevation = kwargs.get('seed_elevation')
    seed_phi0      = kwargs.get('seed_phi0')
    max_steps      = kwargs.get('max_steps')
    phi_batch      = kwargs.get('phi_batch')
    output         = kwargs.get('output')

    # Tracer checks on synthetic fields (radial and toroidal); no data needed
    test_tracer()

    # Full-resolution dumps are <data_dir>/dumps<N>, reduced ones <data_dir>/reduced/dumps<N>
    source = os.path.join(data_dir, 'reduced') if reduced else data_dir
    print(f"Reading B^i of dump {file_num} in {source} ...", flush=True)
    B, grid = read_B(source, file_num, lowres, r_out, phi_batch)

    # Outer horizon of the Kerr black hole
    r_h   = 1. + np.sqrt(1 - grid['a'] * grid['a'])
    seeds = get_seeds(r_h, n_seeds, seed_elevation, seed_phi0)

    # Grid description used by the interpolation
    grid_args = (grid['o1'], grid['d1'], grid['o2'], grid['d2'], grid['o3'], grid['d3'])

    lines, signs, ends = [], [], []
    for i, seed in enumerate(seeds):
        # Direct the line outward at the seed (B^i has no preferred sign)
        b0 = sample_direction(B, seed[0], seed[1], seed[2], *grid_args)
        assert np.isfinite(b0[0]), f"seed {i} lies outside the grid"
        sign = 1. if (np.dot(b0, seed) > 0.) else -1.

        pts, end = trace_fieldline(B, seed, sign, *grid_args, r_h, r_out, max_steps)
        lines.append(pts)
        signs.append(sign)
        ends.append(end)

        r_end   = np.linalg.norm(pts[-1])
        phi_deg = np.degrees(np.arctan2(seed[1], seed[0])) % 360.
        print(f"  seed {i}: elevation {seed_elevation:4.1f} deg, "
              f"phi = {phi_deg:6.1f} deg, "
              f"sign {sign:+.0f}, {len(pts):6d} points, end code {end} "
              f"(0 max steps, 1 horizon, 2 outer edge, 3 grid), r_end = {r_end:.2f}",
              flush=True)

    # Save the line set
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    save = {f'line{i}' : line for i, line in enumerate(lines)}
    np.savez_compressed(output,
                        seeds          = seeds,
                        signs          = np.array(signs),
                        ends           = np.array(ends),
                        dump           = file_num,
                        t              = grid['t'],
                        r_h            = r_h,
                        r_out          = r_out,
                        n_lines        = len(lines),
                        seed_elevation = seed_elevation,
                        **save)
    print(f"Saved {len(lines)} field lines to {output}", flush=True)

def read_B(data_dir, file_num, lowres, r_out, phi_batch):
    """
    Read B^i (internal coordinates) of one dump in azimuthal slabs into one
    in-memory array B[3, nr, nth, nphi] (float32), out to r_out. Nothing is
    written to disk. Returns B and the grid description needed by the
    interpolation: origin / spacing of (x1 = ln r, x2, x3 = phi) at the cell
    corners, the spin and the time.
    """
    read_args = {
        'cgs_data' : True,
        'cgs_grid' : False,
        'coords1D' : True,
        'MBH'      : 10.0,
        'lowres1'  : lowres,
        'lowres2'  : lowres,
        'lowres3'  : lowres,
        'r_max'    : 1.01 * r_out
    }
    H = hr.Read(data_dir, **read_args)
    H.read_params(file_num)
    params = dict(H.params)
    nphi   = int(params['nb3'] * params['bs3'] * H.upscalex3 / lowres)
    grid   = {
        'o1' : float(params['startx1']),
        'd1' : float(params['dx1']),
        'o2' : float(params['startx2']),
        'd2' : float(params['dx2']),
        'o3' : float(params['startx3']),
        'd3' : float(params['dx3']),
        't'  : float(params['t']),
        'a'  : float(params['a'])
    }
    del H

    B = None
    for phi_start in range(0, nphi, phi_batch):
        phi_stop = min(phi_start + phi_batch, nphi)
        H = hr.Read(data_dir, k_min=phi_start, k_max=phi_stop, **read_args)
        H.read_grid(file_num, direct=True)
        H.read_prims(file_num, skip_read_params=True)
        assert abs(float(H.params['t']) - grid['t']) < 1.e-6

        # (4, 1, nr, nth, nphi_slab); component 0 is the unused time slot
        Bs = H.data['B']
        assert (Bs.ndim == 5 and Bs.shape[0] == 4 and Bs.shape[1] == 1
                and Bs.shape[4] == phi_stop - phi_start), Bs.shape
        Bs = Bs[:, 0]

        if (phi_start == 0):
            nr, nth = Bs.shape[1], Bs.shape[2]
            assert (H.block_info['i_min'] == 0 and H.block_info['j_min'] == 0), \
                'the grid does not start at the first radial / theta cell'

            # The interpolation assumes r log-uniform, theta uniform in x2 and
            # phi uniform (cell centres at origin + (i + 1/2) * spacing)
            r  = np.asarray(H.grid['r']).ravel()
            th = np.asarray(H.grid['theta']).ravel()
            ph = np.asarray(H.grid['phi']).ravel()
            r_cells  = grid['o1'] + (np.arange(nr) + .5) * grid['d1']
            th_cells = 0.5 * np.pi * (1. + grid['o2'] + (np.arange(nth) + .5) * grid['d2'])
            assert np.allclose(np.log(r), r_cells, atol=1.e-4), \
                'r is not log-uniform with the cell origin / spacing of the parameters'
            assert np.allclose(th, th_cells, atol=2.e-3), \
                'theta is not uniform in x2 with the cell origin / spacing of the parameters'
            assert abs(ph[0] - (grid['o3'] + .5 * grid['d3'])) < 1.e-3 * grid['d3'], \
                'phi grid does not start at the first cell centre'

            B = np.empty((3, nr, nth, nphi), np.float32)

        B[:, :, :, phi_start:phi_stop] = Bs[1:4]
        del H, Bs
        print(f"  B^i: phi {phi_stop} / {nphi}", flush=True)

    grid['nr'], grid['nth'], grid['nphi'] = nr, nth, nphi
    return B, grid

def get_seeds(r_h, n_seeds, seed_elevation, phi0):
    """
    Seeds on the horizon (r = r_h) at an elevation of seed_elevation degrees
    above the midplane (theta = 90 - elevation), n_seeds equally spaced in
    azimuth starting at phi0 (degrees). Returns Cartesian positions
    (n_seeds, 3) in Rg.
    """
    theta = 0.5 * np.pi - np.radians(seed_elevation)
    phi   = np.radians(phi0) + 2. * np.pi * np.arange(n_seeds) / n_seeds

    x = r_h * np.sin(theta) * np.cos(phi)
    y = r_h * np.sin(theta) * np.sin(phi)
    z = r_h * np.cos(theta) * np.ones_like(phi)
    return np.stack([x, y, z], axis=1)

@njit
def sample_direction(B, x, y, z, o1, d1, o2, d2, o3, d3):
    """
    Unit Cartesian direction of B^i at (x, y, z): B^i is interpolated
    trilinearly in (x1 = ln r, x2 = 2 theta / pi - 1, x3 = phi) between cell
    centres (periodic in phi), then rotated from the internal basis to
    Cartesian. NaNs outside the grid in r or theta, or if B vanishes.
    """
    nan = np.full(3, np.nan)
    r   = math.sqrt(x * x + y * y + z * z)
    if (r <= 0.):
        return nan
    th  = math.acos(max(-1., min(1., z / r)))
    ph  = math.atan2(y, x) % (2. * math.pi)

    # Fractional cell-centre indices
    nr, nth, nph = B.shape[1], B.shape[2], B.shape[3]
    q1 = (math.log(r) - o1) / d1 - .5
    q2 = (2. * th / math.pi - 1. - o2) / d2 - .5
    q3 = (ph - o3) / d3 - .5
    if (q1 < 0. or q1 > nr - 1 or q2 < 0. or q2 > nth - 1):
        return nan

    i  = min(int(q1), nr - 2)
    j  = min(int(q2), nth - 2)
    k  = int(math.floor(q3))
    f1 = q1 - i
    f2 = q2 - j
    f3 = q3 - k
    k0 = k % nph
    k1 = (k + 1) % nph

    # Trilinear interpolation: phi first, then theta, then r
    b = np.zeros(3)
    for c in range(3):
        c00  = B[c, i,     j,     k0] * (1. - f3) + B[c, i,     j,     k1] * f3
        c01  = B[c, i,     j + 1, k0] * (1. - f3) + B[c, i,     j + 1, k1] * f3
        c10  = B[c, i + 1, j,     k0] * (1. - f3) + B[c, i + 1, j,     k1] * f3
        c11  = B[c, i + 1, j + 1, k0] * (1. - f3) + B[c, i + 1, j + 1, k1] * f3
        b[c] = (c00 * (1. - f2) + c01 * f2) * (1. - f1) + (c10 * (1. - f2) + c11 * f2) * f1

    # Internal components (x1 = ln r, x2, x3 = phi) -> orthonormal spherical
    br = r * b[0]
    bt = r * (math.pi / 2.) * b[1]
    bp = r * math.sin(th) * b[2]

    # Orthonormal spherical -> Cartesian
    st, ct = math.sin(th), math.cos(th)
    sp, cp = math.sin(ph), math.cos(ph)
    v = np.array([br * st * cp + bt * ct * cp - bp * sp,
                  br * st * sp + bt * ct * sp + bp * cp,
                  br * ct - bt * st])

    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if (not (n > 0.) or not np.isfinite(n)):
        return nan
    return v / n

@njit
def trace_fieldline(B, p0, sign, o1, d1, o2, d2, o3, d3, r_in, r_out, max_steps):
    """
    RK4 along sign * B-hat from p0 with a step of 1% of r (at least 0.01 Rg).
    Returns the points of the line and the end code: 0 = max_steps reached,
    1 = r < r_in (horizon), 2 = r > r_out (edge of the domain), 3 = left the
    grid or B vanished.
    """
    pts    = np.empty((max_steps + 1, 3))
    pts[0] = p0
    p      = p0.copy()
    end    = 0
    n      = 0
    for step in range(max_steps):
        r = math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
        h = max(0.01 * r, 0.01) * sign

        # Four RK4 stages; stop if any of them leaves the grid
        k1 = sample_direction(B, p[0], p[1], p[2], o1, d1, o2, d2, o3, d3)
        if (np.isnan(k1[0])):
            end = 3
            break
        q  = p + 0.5 * h * k1
        k2 = sample_direction(B, q[0], q[1], q[2], o1, d1, o2, d2, o3, d3)
        if (np.isnan(k2[0])):
            end = 3
            break
        q  = p + 0.5 * h * k2
        k3 = sample_direction(B, q[0], q[1], q[2], o1, d1, o2, d2, o3, d3)
        if (np.isnan(k3[0])):
            end = 3
            break
        q  = p + h * k3
        k4 = sample_direction(B, q[0], q[1], q[2], o1, d1, o2, d2, o3, d3)
        if (np.isnan(k4[0])):
            end = 3
            break

        p  = p + h * (k1 + 2. * k2 + 2. * k3 + k4) / 6.
        n += 1
        pts[n] = p

        # Stop at the horizon or at the outer edge
        r = math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
        if (r < r_in):
            end = 1
            break
        if (r > r_out):
            end = 2
            break
    return pts[:n + 1], end

def test_tracer():
    """
    Check the interpolation and the RK4 integrator on synthetic fields:
    (1) purely radial B (B^x1 = 1): the line is a straight ray from the seed,
        ends at the outer edge (code 2) and is traced inward when sign = -1
        until the horizon (code 1);
    (2) purely toroidal B (B^x3 = 1): the line is a circle of constant r and z.
    """
    nr, nth, nph = 96, 48, 48
    o1, o2, o3   = math.log(1.2), -1., 0.
    d1 = (math.log(300.) - o1) / nr
    d2 = 2. / nth
    d3 = 2. * math.pi / nph
    grid_args = (o1, d1, o2, d2, o3, d3)
    seed = np.array([1.348 * math.sin(math.pi / 4) * math.cos(0.3),
                     1.348 * math.sin(math.pi / 4) * math.sin(0.3),
                     1.348 * math.cos(math.pi / 4)])

    # (1) Radial field: outward to the edge, inward to the horizon
    B = np.zeros((3, nr, nth, nph), np.float32)
    B[0] = 1.
    pts, end = trace_fieldline(B, seed, 1., *grid_args, 1.348, 100., 5000)
    r = np.linalg.norm(pts, axis=1)
    n = pts / r[:, None]
    assert end == 2 and r[-1] > 100., (end, r[-1])
    assert np.abs(n - seed / np.linalg.norm(seed)).max() < 1.e-6, \
        'radial field line is not a straight ray'
    pts, end = trace_fieldline(B, seed * 2., -1., *grid_args, 1.348, 100., 5000)
    assert end == 1 and np.linalg.norm(pts[-1]) < 1.348, (end, np.linalg.norm(pts[-1]))

    # (2) Toroidal field: a circle of constant r and z
    B = np.zeros((3, nr, nth, nph), np.float32)
    B[2] = 1.
    pts, end = trace_fieldline(B, seed * 3., 1., *grid_args, 1.348, 1.e6, 600)
    r = np.linalg.norm(pts, axis=1)
    assert end == 0 and abs(pts[-1, 2] - pts[0, 2]) < 1.e-9, (end, pts[-1, 2] - pts[0, 2])
    assert np.abs(r / r[0] - 1.).max() < 1.e-3, 'toroidal field line does not keep its radius'

    print("Tracer checks passed", flush=True)

if __name__ == '__main__':
    parser  = argparse.ArgumentParser(
                        description="""Trace magnetic field lines from the
                        horizon for the 3D volume render.""")
    parser.add_argument('--data_dir', type=str, required=True,
                        help = """simulation directory holding dumps<N>
                        (or reduced/dumps<N> with --reduced)""")
    parser.add_argument('--reduced', action=argparse.BooleanOptionalAction,
                        default=False,
                        help = """use the reduced dumps (default: False)""")
    parser.add_argument('--file_num', type=int, required=False, default=1980,
                        help = """dump number""")
    parser.add_argument('--lowres', type=int, required=False, default=2,
                        help = """downsampling of B^i in r, theta and phi
                        (default: 2, as for Figure 1)""")
    parser.add_argument('--r_out', type=float, required=False, default=55.,
                        help = """radius (Rg) where the lines stop (default:
                        55, the radius of the render cache)""")
    parser.add_argument('--n_seeds', type=int, required=False, default=8,
                        help = """number of seeds (default: 8)""")
    parser.add_argument('--seed_elevation', type=float, required=False, default=20.,
                        help = """elevation of the seeds above the midplane in
                        degrees (default: 20; -20 for the southern lines)""")
    parser.add_argument('--seed_phi0', type=float, required=False, default=0.,
                        help = """azimuth of the first seed in degrees
                        (default: 0)""")
    parser.add_argument('--max_steps', type=int, required=False, default=40000,
                        help = """maximum RK4 steps (default: 40000)""")
    parser.add_argument('--phi_batch', type=int, required=False, default=128,
                        help = """native phi cells read per slab (default:
                        128)""")
    parser.add_argument('--output', type=str, required=True,
                        help = """output npz file of the field lines""")
    args = parser.parse_args()
    main(**vars(args))
