#!/usr/bin/env python3
"""Volume render of the density of one H-AMR dump (Figure 1 of the Sub-Eddington ApJL).

Figure 1 command (the cache directory already holds the lowres-1 cache, so
the dump is not reread; the field lines are the npz files written by the
field-line tracer):

    python render_volume_density.py --dump 1980 \
        --simulation Transition_XRB_LowMdot_SANE_HiRes --full --lowres 1 \
        --radius 55 --view-radius 36 --azimuth 125 --elevation 20 \
        --density-limits 1e-13 1e-5 --slide --slide-aspect 1.35 --dark --latex \
        --cb-tick-step 2 --pixels 1700 --dpi 200 --phi-batch 32 \
        --cache-dir <cache>/1980_lowres1_r55_phi_major \
        --fieldlines Fieldlines_1980_north_lowres2.npz Fieldlines_1980_south_lowres2.npz \
        --output <out>.png --panel-output <out>_panel.png

The Figure 1 azimuth is 125 deg (viewer at phi = 125 deg, 20 deg above the
midplane); the render's right side therefore shows phi = 215 deg. The
poloidal panels of Figure 1 are cut at the same plane (Figure1_Thin_SANE.py
--phi0 215: phi = 215 deg on the right, 35 deg on the left).

Settings used through their defaults: --sampling nearest,
--density-opacity-limits 1e-13 1e-5, --density-opacity-power 16,
--density-opacity-scale 4, --depth-bins 256, --fieldline-width 1.2.

There is no Cartesian display volume and no interpolation of field values.
The reader repeats coarse AMR values onto its spherical unigrid and skips
cells according to the lowres settings. Each ray accumulates color and
opacity over its path through those spherical bins.

Opacity is a visualization choice, not physical emissivity. Rays are
straight: this is not relativistic radiative transfer.

The image uses the favored cmr.torch density mapping with independent color
and opacity limits. This script reuses the completed native-spherical,
phi-major cache and does not require tracer fields or reread the dump.
"""

import argparse
import gc
import json
import math
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

# Configure these before importing the toolkit or Matplotlib.
os.environ.setdefault('MPI4PY_RC_INITIALIZE', '0')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl_render_volume_density')
file_dir  = os.path.dirname(os.path.abspath(__file__))
read_path = os.path.join(file_dir, '..', 'Read_HAMR_Data')
run_path  = os.path.join(file_dir, '..', '..', 'RUN')
sys.path.insert(0, f'{read_path}')
sys.path.insert(0, f'{run_path}')

import numpy as np
from numba import njit, prange

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator
import cmasher as cmr


@njit
def quadratic_forward(a, b, c):
    """Return positive roots of a*s**2 + b*s + c = 0.

    Here s is distance along a ray. Roots behind the ray or too close to its
    current position are returned as infinity, so they cannot be selected
    as the next boundary crossing.
    """
    if abs(a) < 1e-14:
        # The quadratic becomes a linear equation when a is nearly zero.
        v = -c / b if abs(b) > 1e-14 else math.inf
        return v if v > 1e-9 else math.inf, math.inf

    disc = b * b - 4 * a * c
    if disc < 0:
        return math.inf, math.inf

    # This form avoids subtracting two nearly equal numbers in one root.
    root = math.sqrt(disc)
    q = -0.5 * (b + math.copysign(root, b))
    if q == 0:
        return math.inf, math.inf

    x = q / a
    y = c / q
    return (
        x if x > 1e-9 else math.inf,
        y if y > 1e-9 else math.inf,
    )


@njit
def next_face(x, y, z, vx, vy, vz, i, j, k, origin, delta):
    """Return the distance to the next spherical-bin boundary.

    (x, y, z) is the current position, and (vx, vy, vz) is the unit ray
    direction. Indices (i, j, k) identify the current spherical bin.

    The reader's uniform coordinates are (log(r), 2*theta/pi - 1, phi).
    Their starting values and bin widths are origin and delta.

    Each bin has two radial spheres, two constant-theta cones, and two
    constant-phi half-planes. Check all six faces and take the nearest
    forward intersection.
    """
    r2 = x * x + y * y + z * z
    dot = x * vx + y * vy + z * vz
    best = math.inf

    for side in range(2):
        # Radial face: |position + distance * direction|**2 = radius**2.
        radius = math.exp(origin[0] + (i + side) * delta[0])
        a, b = quadratic_forward(1.0, 2 * dot, r2 - radius * radius)
        best = min(best, a, b)

        # Polar face: z**2 = cos(theta)**2 * r**2.
        theta = (origin[1] + (j + side) * delta[1] + 1) * math.pi / 2
        if theta > 0 and theta < math.pi:
            cosine = math.cos(theta)
            c2 = cosine * cosine

            if abs(cosine) < 1e-12:
                # The equatorial face is the plane z = 0, not a cone.
                crossing = -z / vz if abs(vz) > 1e-14 else math.inf
                if crossing > 1e-9:
                    best = min(best, crossing)
                a, b = math.inf, math.inf
            else:
                a, b = quadratic_forward(
                    vz * vz - c2,
                    2 * (z * vz - c2 * dot),
                    z * z - c2 * r2,
                )

            # Squaring the cone equation includes the opposite hemisphere.
            for distance in (a, b):
                if math.isfinite(distance):
                    zz = z + distance * vz
                    if abs(cosine) < 1e-12 or zz * cosine >= 0:
                        best = min(best, distance)

        # Azimuthal face: x*sin(phi) - y*cos(phi) = 0.
        phi = origin[2] + (k + side) * delta[2]
        sn = math.sin(phi)
        cs = math.cos(phi)
        denom = vx * sn - vy * cs
        if abs(denom) > 1e-14:
            distance = -(x * sn - y * cs) / denom
            if distance > 1e-9:
                # Keep the requested meridian, not its opposite half-plane.
                xx = x + distance * vx
                yy = y + distance * vy
                if xx * cs + yy * sn >= -1e-10:
                    best = min(best, distance)

    return best


@njit(inline='always')
def trilinear_sample(field, q1, q2, q3):
    """Interpolate cell-centered data; wrap phi and clamp r/theta edges."""
    n1, n2, n3 = field.shape
    if q1 <= 0.0:
        i0, f1 = 0, 0.0
    elif q1 >= n1 - 1:
        i0, f1 = n1 - 2, 1.0
    else:
        i0 = int(math.floor(q1))
        f1 = q1 - i0
    if q2 <= 0.0:
        j0, f2 = 0, 0.0
    elif q2 >= n2 - 1:
        j0, f2 = n2 - 2, 1.0
    else:
        j0 = int(math.floor(q2))
        f2 = q2 - j0
    k_floor = math.floor(q3)
    k0 = int(k_floor) % n3
    f3 = q3 - k_floor
    i1, j1, k1 = i0 + 1, j0 + 1, (k0 + 1) % n3

    c000 = field[i0, j0, k0]
    c001 = field[i0, j0, k1]
    c010 = field[i0, j1, k0]
    c011 = field[i0, j1, k1]
    c100 = field[i1, j0, k0]
    c101 = field[i1, j0, k1]
    c110 = field[i1, j1, k0]
    c111 = field[i1, j1, k1]
    if not (
        math.isfinite(c000) and math.isfinite(c001)
        and math.isfinite(c010) and math.isfinite(c011)
        and math.isfinite(c100) and math.isfinite(c101)
        and math.isfinite(c110) and math.isfinite(c111)
    ):
        return field[
            min(n1 - 1, max(0, int(math.floor(q1 + 0.5)))),
            min(n2 - 1, max(0, int(math.floor(q2 + 0.5)))),
            int(math.floor(q3 + 0.5)) % n3,
        ]

    c00 = c000 * (1.0 - f1) + c100 * f1
    c01 = c001 * (1.0 - f1) + c101 * f1
    c10 = c010 * (1.0 - f1) + c110 * f1
    c11 = c011 * (1.0 - f1) + c111 * f1
    c0 = c00 * (1.0 - f2) + c10 * f2
    c1 = c01 * (1.0 - f2) + c11 * f2
    return c0 * (1.0 - f3) + c1 * f3


@njit(inline='always')
def cell_extinction_color(
    log_density_value,
    color_min,
    color_max,
    density_opacity_min,
    density_opacity_max,
    opacity_power,
    opacity_scale,
    color_table,
):
    """Return extinction and source RGB for one spherical cell."""
    density_fraction = max(
        0.0,
        min(
            1.0,
            (log_density_value - color_min) / (color_max - color_min),
        ),
    )
    density_opacity_fraction = max(
        0.0,
        min(
            1.0,
            (log_density_value - density_opacity_min)
            / (density_opacity_max - density_opacity_min),
        ),
    )
    extinction = opacity_scale * density_opacity_fraction ** opacity_power
    color = int(density_fraction * 4095)
    return (
        extinction,
        color_table[color, 0],
        color_table[color, 1],
        color_table[color, 2],
    )


@njit(parallel=True)
def raycast(
    log_density,
    origin,
    delta,
    offset,
    radius,
    rh,
    color_table,
    pixels_y,
    pixels_x,
    azimuth,
    elevation,
    view_half_width_x,
    view_half_width_y,
    color_min,
    color_max,
    density_opacity_min,
    density_opacity_max,
    opacity_power,
    opacity_scale,
    sampling_mode,
    depth_transmission,
):
    """Integrate constant cell colors and opacity along orthographic rays.

    depth_transmission (optional, float32 (pixels_y, pixels_x, K), filled with
    ones by the caller) receives, per pixel, the transmission from the viewer
    down to the depths d_k = radius - 2 radius k / (K - 1) (d toward the
    viewer), so overlaid lines can be occluded by the gas in front of them.

    The density array contains log10 values. All distances are in Rg. The
    returned image has RGB channels; the other return values count failed
    rays and the maximum number of traversed segments.

    Numba compiles the loops and distributes image rows across threads.
    """
    # cmr.torch begins at black, so a black background makes transparent
    # low-density gas recede while the bright dense material stands out.
    image = np.zeros((pixels_y, pixels_x, 3), np.float32)
    failures = np.zeros(pixels_y, np.int64)
    max_segments = np.zeros(pixels_y, np.int64)
    opacity = np.zeros((pixels_y, pixels_x), np.float32)

    az = azimuth * math.pi / 180
    el = elevation * math.pi / 180

    # Camera basis: n points toward the viewer, u is image-horizontal,
    # and w is image-vertical. Rays travel away from the viewer along -n.
    nx = math.cos(el) * math.cos(az)
    ny = math.cos(el) * math.sin(az)
    nz = math.sin(el)
    ux = -math.sin(az)
    uy = math.cos(az)
    wx = -math.sin(el) * math.cos(az)
    wy = -math.sin(el) * math.sin(az)
    wz = math.cos(el)
    vx = -nx
    vy = -ny
    vz = -nz

    for row in prange(pixels_y):
        B = (row / (pixels_y - 1) * 2 - 1) * view_half_width_y
        for col in range(pixels_x):
            A = (col / (pixels_x - 1) * 2 - 1) * view_half_width_x
            impact2 = A * A + B * B
            if impact2 >= radius * radius:
                continue

            # Start on the front of the outer sphere. A and B are image
            # coordinates; b is the corresponding point in the sky plane.
            front = math.sqrt(radius * radius - impact2)
            bx = ux * A + wx * B
            by = uy * A + wy * B
            bz = wz * B
            hits_horizon = impact2 < rh * rh
            ray_end = (
                front - math.sqrt(rh * rh - impact2)
                if hits_horizon
                else 2 * front
            )
            px = bx + nx * front
            py = by + ny * front
            pz = bz + nz * front

            ray_distance = 0.0
            transmission = 1.0
            kb = 0
            n_depth = 0
            if depth_transmission is not None:
                n_depth = depth_transmission.shape[2]
                # Depths in front of the sphere: no gas, transmission 1
                while kb < n_depth and radius - 2 * radius * kb / (n_depth - 1) >= front:
                    kb += 1
            red = 0.0
            green = 0.0
            blue = 0.0
            num_segments = 0

            while (
                ray_distance < ray_end - 1e-9
                and transmission > 1e-7
                and num_segments < 20000
            ):
                # Query just beyond a face to identify the next cell.
                # Include that tiny offset in the integrated path length.
                epsilon = min(1e-8, (ray_end - ray_distance) * 0.1)
                x = px + vx * (ray_distance + epsilon)
                y = py + vy * (ray_distance + epsilon)
                z = pz + vz * (ray_distance + epsilon)
                r = math.sqrt(x * x + y * y + z * z)
                theta = math.acos(max(-1.0, min(1.0, z / r)))
                phi = math.atan2(y, x) % (2 * math.pi)

                # Coordinate conversion identifies a cell; it does not
                # interpolate that cell's density.
                i = int(math.floor((math.log(r) - origin[0]) / delta[0]))
                j = int(
                    math.floor(
                        (2 * theta / math.pi - 1 - origin[1]) / delta[1]
                    )
                )
                k = int(math.floor((phi - origin[2]) / delta[2]))
                distance = next_face(
                    x, y, z, vx, vy, vz, i, j, k, origin, delta
                )
                path_length = min(ray_end - ray_distance, distance + epsilon)
                if not math.isfinite(path_length) or path_length <= 0:
                    failures[row] += 1
                    break
                segment_transmission = transmission
                segment_extinction = 0.0

                # Convert global spherical indices to cached-array indices.
                ii = i - offset[0]
                jj = j - offset[1]
                kk = k - offset[2]
                if (
                    0 <= ii < log_density.shape[0]
                    and 0 <= jj < log_density.shape[1]
                    and 0 <= kk < log_density.shape[2]
                ):
                    if sampling_mode == 0:
                        log_density_value = log_density[ii, jj, kk]
                    else:
                        # Sample at the segment midpoint in the native
                        # (log r, normalized theta, phi) coordinates.
                        sample_distance = 0.5 * path_length
                        sample_x = x + vx * sample_distance
                        sample_y = y + vy * sample_distance
                        sample_z = z + vz * sample_distance
                        sample_r = math.sqrt(
                            sample_x * sample_x
                            + sample_y * sample_y
                            + sample_z * sample_z
                        )
                        sample_theta = math.acos(
                            max(-1.0, min(1.0, sample_z / sample_r))
                        )
                        sample_phi = math.atan2(sample_y, sample_x) % (2 * math.pi)
                        q1 = (
                            (math.log(sample_r) - origin[0]) / delta[0]
                            - offset[0] - 0.5
                        )
                        q2 = (
                            (2 * sample_theta / math.pi - 1 - origin[1])
                            / delta[1] - offset[1] - 0.5
                        )
                        q3 = (
                            (sample_phi - origin[2]) / delta[2]
                            - offset[2] - 0.5
                        )
                        log_density_value = trilinear_sample(
                            log_density, q1, q2, q3
                        )
                    if math.isfinite(log_density_value):
                        extinction, source_red, source_green, source_blue = (
                            cell_extinction_color(
                                log_density_value,
                                color_min,
                                color_max,
                                density_opacity_min,
                                density_opacity_max,
                                opacity_power,
                                opacity_scale,
                                color_table,
                            )
                        )
                        # Exact constant-coefficient transfer across this cell.
                        alpha = -math.expm1(-extinction * path_length)
                        segment_extinction = extinction
                        red += transmission * alpha * source_red
                        green += transmission * alpha * source_green
                        blue += transmission * alpha * source_blue
                        transmission *= 1 - alpha

                if depth_transmission is not None:
                    # Depths inside this cell: exact attenuation to that depth
                    depth_start = front - ray_distance
                    depth_end = depth_start - path_length
                    while (kb < n_depth
                           and radius - 2 * radius * kb / (n_depth - 1) >= depth_end):
                        s = depth_start - (radius - 2 * radius * kb / (n_depth - 1))
                        depth_transmission[row, col, kb] = (
                            segment_transmission * math.exp(-segment_extinction * max(s, 0.0)))
                        kb += 1
                ray_distance += path_length
                num_segments += 1

            if depth_transmission is not None:
                # Beyond the end of the ray (horizon, opaque gas, far side)
                while kb < n_depth:
                    depth_transmission[row, col, kb] = transmission
                    kb += 1
            if num_segments >= 20000:
                failures[row] += 1
            max_segments[row] = max(max_segments[row], num_segments)

            # Black background (and black horizon): the transmitted part adds nothing.
            image[row, col, 0] = red
            image[row, col, 1] = green
            image[row, col, 2] = blue
            opacity[row, col] = 1.0 - transmission

    return image, opacity, int(failures.sum()), int(max_segments.max())


def load_fields(options):
    options.cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = options.cache_dir / 'metadata.json'
    identity = dict(
        simulation=options.simulation,
        dump=options.dump,
        lowres=options.lowres,
        reduced=not options.full,
        radius=options.radius,
    )

    if options.reuse_cache:
        metadata = json.loads(meta_path.read_text())
        if any(metadata[k] != v for k, v in identity.items()):
            raise ValueError('Cache does not match requested data/settings')
        log_density = np.load(options.cache_dir / 'logrho.npy', mmap_mode='r')
        if metadata.get('cache_layout', 'spherical') == 'phi-major':
            log_density = log_density.transpose(1, 2, 0)
    else:
        if meta_path.exists():
            raise ValueError(
                'Cache exists: use --reuse-cache or a different directory'
            )
        # The H-AMR reader is needed only to build the cache.
        import hamr_read as hr
        if options.data_dir is None:
            raise ValueError('Building the cache needs --data-dir (the simulation directory)')
        # Full-resolution dumps are <data-dir>/dumps<N>, reduced ones <data-dir>/reduced/dumps<N>.
        source = Path(options.data_dir) / ('' if options.full else 'reduced')
        args = dict(
            lowres1=options.lowres,
            lowres2=options.lowres,
            lowres3=options.lowres,
            cgs_data=True,
            cgs_grid=False,
            coords1D=True,
            MBH=10.0,
            r_max=options.radius * 1.01,
        )
        reader = hr.Read(str(source), **args)
        reader.read_params(options.dump)
        params = dict(reader.params)
        num_phi_cells = int(
            params['nb3'] * params['bs3'] * reader.upscalex3 / options.lowres
        )

        # Check both file numbering and the total stored block count.
        files = {
            int(f.name[8:]): f
            for f in (source / f'dumps{options.dump}').iterdir()
            if f.name.startswith('new_dump')
        }
        assert set(files) == set(range(max(files) + 1)), 'Missing dump files'
        num_variables = (
            9
            + 5 * reader.physics['RAD_M1']
            + 2 * reader.physics['TWO_T']
            + 2 * reader.physics['DOTRACER']
            + reader.physics['DUMP_DISS']
        )
        assert not any(
            reader.physics[k]
            for k in [
                'RESISTIVE', 'P_NUM', 'DO_YE', 'NEUTRINOS_M1', 'DO_NUCLEAR'
            ]
        )
        bytes_per_block = (
            int(params['bs1'])
            * int(params['bs2'])
            * int(params['bs3'])
            * num_variables
            * 4
        )
        assert all(
            f.stat().st_size % bytes_per_block == 0 for f in files.values()
        )
        assert (
            sum(f.stat().st_size for f in files.values()) // bytes_per_block
            == int(params['n_active_total'])
        )
        print('INPUT COMPLETE', params['n_active_total'], 'blocks', flush=True)
        del reader
        gc.collect()

        # Read azimuthal slabs to limit memory use. Disk-backed arrays retain
        # spherical indexing and contain no Cartesian resampling.
        invalid_entries = 0
        for phi_start in range(0, num_phi_cells, options.phi_batch):
            phi_stop = min(phi_start + options.phi_batch, num_phi_cells)
            reader = hr.Read(
                str(source), k_min=phi_start, k_max=phi_stop, **args
            )
            reader.read_grid(options.dump, direct=True)
            reader.read_prims(options.dump, skip_read_params=True)
            assert abs(float(reader.params['t']) - float(params['t'])) < 1e-6

            if phi_start == 0:
                shape = (*reader.data['rho'].shape[1:3], num_phi_cells)
                metadata = dict(
                    identity,
                    cache_layout=options.cache_layout,
                    shape=shape,
                    origin=[
                        float(params['startx1']),
                        float(params['startx2']),
                        float(params['startx3']),
                    ],
                    delta=[
                        float(params['dx1']),
                        float(params['dx2']),
                        float(params['dx3']),
                    ],
                    offset=[
                        int(reader.block_info['i_min']),
                        int(reader.block_info['j_min']),
                        0,
                    ],
                    time=float(params['t']),
                    rh=1 + np.sqrt(1 - float(params['a']) ** 2),
                )
                storage_shape = (
                    (shape[2], shape[0], shape[1])
                    if options.cache_layout == 'phi-major' else shape
                )
                log_density = np.lib.format.open_memmap(
                    options.cache_dir / 'logrho.npy',
                    mode='w+',
                    dtype=np.float32,
                    shape=storage_shape,
                )
                if options.cache_layout == 'phi-major':
                    log_density = log_density.transpose(1, 2, 0)
                print(
                    'SPHERICAL CACHE', shape, 'bytes', np.prod(shape) * 4,
                    flush=True,
                )

            assert list(reader.data['rho'].shape[1:3]) == list(shape[:2])
            values = reader.data['rho'][0]
            if getattr(options, 'ds_smooth', None) is not None:
                # Density is converted to cgs with each dump's own density_scale, which the code changes between dumps (up to 50 %),
                # making the frames flash. Multiply by smooth_scale / this_scale so every frame uses the smoothed scale.
                values = values * np.float32(options.ds_smooth / float(reader.params['density_scale']))
            valid = np.isfinite(values) & (values > 0)
            invalid_entries += int((~valid).sum())
            log_values = np.full(values.shape, np.nan, np.float32)
            np.log10(values, out=log_values, where=valid)
            log_density[:, :, phi_start:phi_stop] = log_values

            log_density.flush()
            del reader, values, valid, log_values
            gc.collect()
            print('READ PHI', phi_stop, '/', num_phi_cells, flush=True)

        metadata['invalid_field_entries'] = invalid_entries
        meta_path.write_text(json.dumps(metadata, indent=2))

    return log_density, metadata


# Field-line drawing: camera() and draw_fieldlines() copied verbatim from the
# toolkit's ULX_Figure_3D_Fieldlines.py (the code used for Figure 1).

def camera(p, az, el):
    """
    Image coordinates (A to the right, B up) and depth d toward the viewer of
    points p (N, 3) in the camera of the ray caster (azimuth az, elevation el
    in deg): u = (-sin az, cos az, 0), w = (-sin el cos az, -sin el sin az,
    cos el), n = (cos el cos az, cos el sin az, sin el) points to the viewer.
    """
    a, e = math.radians(az), math.radians(el)
    A = -p[:, 0] * math.sin(a) + p[:, 1] * math.cos(a)
    B = (-p[:, 0] * math.sin(e) * math.cos(a) - p[:, 1] * math.sin(e) * math.sin(a)
         + p[:, 2] * math.cos(e))
    d = (p[:, 0] * math.cos(e) * math.cos(a) + p[:, 1] * math.cos(e) * math.sin(a)
         + p[:, 2] * math.sin(e))
    return A, B, d

def draw_fieldlines(ax, lines, r_h, az, el, view, line_width, visibility=None):
    """
    Draw white field lines on a 3D panel of half-width view (Rg). A point is
    hidden when it projects inside the horizon disc and lies behind the front
    surface of the horizon sphere (the ray caster's test); segments touching a
    hidden point are dropped. Brightness encodes depth toward the viewer: the
    colour is white times 0.2 + 0.8 * clip((d + view) / (2 view)), far segments
    are drawn first. visibility (optional): function (A, B, d) -> transmission
    of the gas in front of each point (1 = unobstructed); a segment's opacity
    is the mean of its end points' transmission.
    """
    segs, depth, vis = [], [], []
    for p in lines:
        A, B, d = camera(p, az, el)
        b2      = A * A + B * B
        hidden  = (b2 < r_h ** 2) & (d < np.sqrt(np.maximum(r_h ** 2 - b2, 0.)))
        xy      = np.stack([A, B], axis=1)
        seg     = np.stack([xy[:-1], xy[1:]], axis=1)
        keep    = ~(hidden[:-1] | hidden[1:])
        segs.append(seg[keep])
        depth.append((0.5 * (d[:-1] + d[1:]))[keep])
        if visibility is not None:
            T = visibility(A, B, d)
            vis.append((0.5 * (T[:-1] + T[1:]))[keep])
    segs  = np.concatenate(segs)
    depth = np.concatenate(depth)
    lum   = 0.2 + 0.8 * np.clip((depth + view) / (2. * view), 0., 1.)
    order = np.argsort(depth)
    colors = lum[order, None] * np.ones((1, 3))
    if visibility is not None:
        alpha  = np.clip(np.concatenate(vis)[order], 0., 1.)
        colors = np.concatenate([colors, alpha[:, None]], axis=1)
    ax.add_collection(LineCollection(segs[order],
        colors=colors, linewidths=line_width, zorder=2))


# Projected image width / height. ``--view-radius`` sets the horizontal
# half-width; the vertical half-width and horizontal pixel count follow this
# aspect ratio automatically.
PANEL_ASPECT = 7.0 / 6.0


def main(**kwargs):
    simulation             = kwargs.get('simulation')
    dump                   = kwargs.get('dump')
    lowres                 = kwargs.get('lowres')
    full                   = kwargs.get('full')
    data_dir               = kwargs.get('data_dir')
    cache_dir              = kwargs.get('cache_dir')
    ds_smooth_json         = kwargs.get('ds_smooth_json')
    phi_batch              = kwargs.get('phi_batch')
    radius                 = kwargs.get('radius')
    view_radius            = kwargs.get('view_radius')
    azimuth                = kwargs.get('azimuth')
    elevation              = kwargs.get('elevation')
    pixels                 = kwargs.get('pixels')
    sampling               = kwargs.get('sampling')
    density_limits         = kwargs.get('density_limits')
    density_opacity_limits = kwargs.get('density_opacity_limits')
    density_opacity_power  = kwargs.get('density_opacity_power')
    density_opacity_scale  = kwargs.get('density_opacity_scale')
    depth_bins             = kwargs.get('depth_bins')
    fieldlines             = kwargs.get('fieldlines')
    fieldline_width        = kwargs.get('fieldline_width')
    no_fieldline_occlusion = kwargs.get('no_fieldline_occlusion')
    slide                  = kwargs.get('slide')
    slide_aspect           = kwargs.get('slide_aspect')
    dark                   = kwargs.get('dark')
    latex                  = kwargs.get('latex')
    cb_tick_step           = kwargs.get('cb_tick_step')
    dpi                    = kwargs.get('dpi')
    output                 = kwargs.get('output')
    panel_output           = kwargs.get('panel_output')

    # Slide layout: larger fonts and its own panel aspect ratio
    font_scale   = 1.6 if slide else 1.0
    panel_aspect = slide_aspect if slide else PANEL_ASPECT

    set_plot_style(dark, latex, font_scale)

    # Load (or build) the native-spherical log-density cache
    cache_dir = cache_dir or Path(
        'Averages/Transition_XRB_LowMdot_SANE_HiRes/Reduced_Resolution/'
        'Render_Collapse_3D_Cache/7918_lowres1_r40_phi_major'
    )
    if ds_smooth_json:
        ds_smooth = json.loads(ds_smooth_json.read_text())[str(dump)]['ds_smooth']
    else:
        ds_smooth = None
    cache_options = SimpleNamespace(
        cache_dir    = cache_dir,
        simulation   = simulation,
        dump         = dump,
        lowres       = lowres,
        full         = full,
        data_dir     = data_dir,
        radius       = radius,
        phi_batch    = phi_batch,
        cache_layout = 'phi-major',
        reuse_cache  = (cache_dir / 'metadata.json').exists(),
        ds_smooth    = ds_smooth
    )
    print('MODEL', simulation, 'CACHE', cache_dir, flush=True)
    log_density, meta = load_fields(cache_options)
    if min(log_density.shape) < 2:
        raise ValueError('Trilinear sampling requires at least two cells per axis')

    # Color and opacity limits (log10), colormap and image size
    color_min,   color_max   = np.log10(density_limits)
    opacity_min, opacity_max = np.log10(density_opacity_limits)
    color_table = cmr.torch(np.linspace(0, 1, 4096))[:, :3].astype(np.float32)
    pixels_y    = pixels
    pixels_x    = max(2, round(pixels * panel_aspect))
    edge_x      = view_radius
    edge_y      = edge_x / panel_aspect

    # Transmission to each depth, per pixel, for occluding the field lines
    if fieldlines:
        depth_T = np.ones((pixels_y, pixels_x, depth_bins), np.float32)
    else:
        depth_T = None

    image, alpha, failures, segments = raycast(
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
        density_opacity_power,
        density_opacity_scale,
        int(sampling == 'trilinear'),
        depth_T
    )
    print('TRAVERSAL', failures, segments, flush=True)
    if failures:
        raise RuntimeError('ray traversal failed')

    # Figure: thin colorbar axis on top, image panel below
    if slide:
        # 13.333 x 7.5 in: margins in inches so the image panel is 2.1:1 (11.98 x 5.70 in)
        fig = plt.figure(figsize=(13.333, 7.5))
        fig.subplots_adjust(left=1.0 / 13.333, right=1 - 0.35 / 13.333,
                            bottom=0.78 / 7.5, top=1 - 1.2 / 7.5)
    else:
        fig = plt.figure(figsize=(4.4, 3.8))
        fig.subplots_adjust(left=.14, right=.96, bottom=.14, top=.84)
    grid = fig.add_gridspec(2, 1, height_ratios=[.04, 1.], hspace=.055)
    cax  = fig.add_subplot(grid[0, 0])
    ax   = fig.add_subplot(grid[1, 0])

    ax.imshow(image, origin='lower', extent=[-edge_x, edge_x, -edge_y, edge_y],
              interpolation='nearest', rasterized=True)
    ax.set_aspect('equal')
    ax.set_xlim(-edge_x, edge_x)
    ax.set_ylim(-edge_y, edge_y)

    # Field lines, hidden behind the horizon and faded by the gas in front of them
    if fieldlines:
        lines, r_h = load_fieldlines(fieldlines, dump, meta['rh'])

        def visibility(A, B, d):
            return calc_line_visibility(A, B, d, depth_T, edge_x, edge_y, radius)

        draw_fieldlines(ax, lines, r_h, azimuth, elevation,
                        view_radius, fieldline_width,
                        visibility=None if no_fieldline_occlusion else visibility)
        print('FIELDLINES', len(lines), 'lines from',
              [str(f) for f in fieldlines], flush=True)

    ax.set_xlabel(r'$\mathrm{Projected} \: R \: (R_g)$')
    ax.set_ylabel(r'$\mathrm{Projected} \: z \: (R_g)$', labelpad=0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, symmetric=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, symmetric=True))

    # Colorbar axis: same width as the (equal-aspect) image panel, just above it
    ax.apply_aspect()
    pos  = ax.get_position()
    cpos = cax.get_position()
    cax.set_position([pos.x0, pos.y1 + .008, pos.width, cpos.height])
    add_density_colorbar(fig, cax, density_limits, cb_tick_step,
                         slide, font_scale)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi)
    print('SAVED', output, flush=True)

    # Image panel alone (no frame, ticks or colorbar) for composing a figure
    if panel_output:
        for spine in ax.spines.values():
            spine.set_visible(False)
        bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        panel_output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(panel_output, dpi=dpi, bbox_inches=bbox, pad_inches=0)
        print('SAVED PANEL', panel_output, 'extent',
              [-edge_x, edge_x, -edge_y, edge_y], flush=True)


def set_plot_style(dark, latex, font_scale):
    """Matplotlib settings: black background (dark), LaTeX text, font sizes."""
    if dark:
        plt.rcParams.update({
            'figure.facecolor'  : 'black',
            'savefig.facecolor' : 'black',
            'axes.facecolor'    : 'black',
            'text.color'        : 'white',
            'axes.labelcolor'   : 'white',
            'xtick.color'       : 'white',
            'ytick.color'       : 'white',
            'axes.edgecolor'    : 'white'
        })
    plt.rcParams.update({
        'text.usetex'       : bool(latex),
        'font.family'       : 'serif',
        'font.size'         : 9 * font_scale,
        'axes.labelsize'    : 10 * font_scale,
        'xtick.labelsize'   : 9 * font_scale,
        'ytick.labelsize'   : 9 * font_scale,
        'axes.linewidth'    : .7,
        'xtick.major.size'  : 4,
        'ytick.major.size'  : 4,
        'xtick.major.width' : .7,
        'ytick.major.width' : .7,
        'pdf.fonttype'      : 42,
        'ps.fonttype'       : 42
    })


def load_fieldlines(fnames, dump, rh):
    """
    Field lines from the npz files of the field-line tracer, checked against
    the dump and horizon radius of the render. Returns the list of (N, 3)
    lines and the horizon radius stored with them (of the last file).
    """
    lines = []
    for fname in fnames:
        fl = np.load(fname)
        assert int(fl['dump']) == dump, ('field lines are of dump', int(fl['dump']))
        assert abs(float(fl['r_h']) - rh) < 1e-3, ('horizon radius differs', float(fl['r_h']), rh)
        lines += [fl[f'line{i}'] for i in range(int(fl['n_lines']))]
    return lines, float(fl['r_h'])


def calc_line_visibility(A, B, d, depth_T, edge_x, edge_y, radius):
    """
    Transmission of the gas between the viewer and the points (A, B, d), read
    from the ray caster's per-pixel depth table depth_T (nearest pixel, linear
    in depth). Points outside the image or the data sphere are unobstructed.
    """
    pixels_y, pixels_x, K = depth_T.shape
    col = np.clip(np.rint((A / edge_x + 1.) / 2. * (pixels_x - 1)).astype(int), 0, pixels_x - 1)
    row = np.clip(np.rint((B / edge_y + 1.) / 2. * (pixels_y - 1)).astype(int), 0, pixels_y - 1)
    q   = np.clip((radius - d) / (2. * radius) * (K - 1), 0., K - 1.)
    k0  = np.minimum(np.floor(q).astype(int), K - 2)
    f   = q - k0
    T   = (1. - f) * depth_T[row, col, k0] + f * depth_T[row, col, k0 + 1]
    outside = (np.abs(A) > edge_x) | (np.abs(B) > edge_y) | (A * A + B * B >= radius ** 2)
    return np.where(outside, 1., T)


def add_density_colorbar(fig, cax, density_limits, cb_tick_step, slide, font_scale):
    """Horizontal cmr.torch density colorbar with ticks and label on top."""
    density_map = plt.cm.ScalarMappable(norm=LogNorm(*density_limits), cmap=cmr.torch)
    density_cb  = fig.colorbar(density_map, cax=cax, orientation='horizontal',
                               extend='both', extendfrac=.07)
    if cb_tick_step:
        k0 = round(math.log10(density_limits[0]))
        k1 = round(math.log10(density_limits[1]))
        density_cb.set_ticks([10.**k for k in range(k0, k1 + 1, cb_tick_step)])
    else:
        density_cb.set_ticks(np.logspace(np.log10(density_limits[0]),
                                         np.log10(density_limits[1]), 4))
    density_cb.minorticks_off()
    density_cb.set_label(r'$\rho \: (\rm{g}/\rm{cm}^3)$',
                         labelpad=(5 if not slide else 30), fontsize=12 * font_scale)
    density_cb.ax.xaxis.set_ticks_position('top')
    density_cb.ax.xaxis.set_label_position('top')
    density_cb.ax.tick_params(labelsize=11 * font_scale, length=3, width=.7, pad=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
                        description="""Native-spherical volume rendering of the
                        density of one H-AMR dump.""")

    # Data and cache
    parser.add_argument('--simulation', type=str, required=False,
                        default='TRANS_XRB_LOW_SANE_HR',
                        help = """simulation name (checked against the cache)""")
    parser.add_argument('--dump', type=int, required=False, default=7918,
                        help = """dump number""")
    parser.add_argument('--lowres', type=int, required=False, default=1,
                        help = """stride applied equally in r, theta and phi""")
    parser.add_argument('--full', action='store_true', required=False,
                        help = """read the full-resolution dumps (dumps<N>)
                        instead of reduced/dumps<N>""")
    parser.add_argument('--data-dir', type=Path, required=False, default=None,
                        help = """simulation directory holding dumps<N> (with
                        --full) or reduced/dumps<N>; needed only to build
                        the cache""")
    parser.add_argument('--cache-dir', type=Path, required=False,
                        help = """directory of the native-spherical log-density
                        cache (built there if it has no metadata.json)""")
    parser.add_argument('--ds-smooth-json', type=Path, required=False, default=None,
                        help = """JSON {dump: {ds, ds_smooth}}: rescale the cgs
                        density of --dump from its own density_scale to
                        ds_smooth (removes frame-to-frame flashing from the
                        changing unit scale)""")
    parser.add_argument('--phi-batch', type=int, required=False, default=64,
                        help = """number of native azimuthal cells loaded per
                        cache-building slab""")

    # Camera and ray casting
    parser.add_argument('--radius', type=float, required=False, default=40.,
                        help = """outer radius of the rendered data in Rg""")
    parser.add_argument('--view-radius', type=float, required=False, default=30.,
                        help = """horizontal camera half-width in Rg; the
                        vertical extent follows the panel aspect ratio""")
    parser.add_argument('--azimuth', type=float, required=False, default=35.,
                        help = """azimuth of the viewer in deg""")
    parser.add_argument('--elevation', type=float, required=False, default=28.,
                        help = """elevation of the viewer above the midplane
                        in deg""")
    parser.add_argument('--pixels', type=int, required=False, default=900,
                        help = """vertical ray count; the horizontal count
                        follows the panel aspect ratio""")
    parser.add_argument('--sampling', choices=['nearest','trilinear'],
                        required=False, default='nearest',
                        help = """density sampling along the rays""")

    # Color and opacity
    parser.add_argument('--density-limits', nargs=2, type=float, required=False,
                        default=[1e-10,1e-1],
                        help = """density limits of the colormap (g/cm^3)""")
    parser.add_argument('--density-opacity-limits', nargs=2, type=float,
                        required=False, default=[1e-13,1e-5],
                        help = """density limits of the opacity mapping
                        (g/cm^3)""")
    parser.add_argument('--density-opacity-power', type=float, required=False,
                        default=16.,
                        help = """power of the opacity mapping""")
    parser.add_argument('--density-opacity-scale', type=float, required=False,
                        default=4.,
                        help = """extinction per Rg at the upper opacity
                        limit""")

    # Field lines
    parser.add_argument('--fieldlines', type=Path, nargs='+', required=False,
                        default=None,
                        help = """field-line set (npz with dump, r_h, n_lines,
                        line0, line1, ... as (N, 3) Cartesian points in Rg):
                        drawn in white over the render with depth-shaded
                        lighting""")
    parser.add_argument('--fieldline-width', type=float, required=False,
                        default=1.2,
                        help = """line width of the field lines (default 1.2)""")
    parser.add_argument('--depth-bins', type=int, required=False, default=256,
                        help = """depth samples per pixel of the transmission
                        table used to occlude the field lines by the gas in
                        front of them (default 256 over the 2 radius ray)""")
    parser.add_argument('--no-fieldline-occlusion', action='store_true',
                        required=False,
                        help = """draw the field lines over the render without
                        gas occlusion (horizon occlusion only)""")

    # Figure
    parser.add_argument('--slide', action='store_true', required=False,
                        help = """16:9 PowerPoint/Keynote slide layout: 13.333
                        x 7.5 in figure, image panel 2.1:1 (vertical half-range
                        = view-radius/2.1), larger fonts. Use with --pixels
                        1140 --dpi 200.""")
    parser.add_argument('--slide-aspect', type=float, required=False, default=2.1,
                        help = """width:height of the image panel in --slide
                        mode (default 2.1; smaller shows more in z: the
                        vertical half-range is view-radius / aspect)""")
    parser.add_argument('--dark', action='store_true', required=False,
                        help = """black figure background with white text,
                        ticks and frame""")
    parser.add_argument('--latex', action='store_true', required=False,
                        help = """render all text with LaTeX (needs latex on
                        PATH; the script stops if it is missing)""")
    parser.add_argument('--cb-tick-step', type=int, required=False, default=None,
                        help = """colorbar ticks at every STEP decades from the
                        lower to the upper density limit (e.g. 2 gives 1e-13,
                        1e-11, ..., 1e-5). Default: four log-spaced ticks.""")
    parser.add_argument('--dpi', type=int, required=False, default=300,
                        help = """output dpi""")
    parser.add_argument('--output', type=Path, required=False, default=Path(
                        'Images/Transition_XRB_LowMdot_SANE_HiRes/Reduced_Resolution/QuickView/'
                        'Render_Collapse_3D/'
                        'Density_3D_007918_lowres1_r40_window30_torch_rho1e-10_1e-1_'
                        'opacity1e-13_1e-5_power16_scale4.png'),
                        help = """output image""")
    parser.add_argument('--panel-output', type=Path, required=False, default=None,
                        help = """also save the image panel alone (inside the
                        axes frame: render and field lines; no ticks or
                        colorbar) for composing a multi-panel figure""")
    args = parser.parse_args()

    # Check the requested limits, resolution, geometry and opacity
    for key in ['density_limits', 'density_opacity_limits']:
        lo, hi = getattr(args, key)
        if not (0 < lo < hi):
            parser.error(f'invalid {key}')
    if (args.pixels < 2 or args.phi_batch < 1 or args.lowres < 1
            or args.radius <= 0 or args.view_radius <= 0
            or args.density_opacity_power <= 0
            or args.density_opacity_scale <= 0):
        parser.error('invalid resolution, geometry, or opacity setting')
    if args.latex:
        if shutil.which('latex') is None or shutil.which('dvipng') is None:
            parser.error('--latex needs latex and dvipng on PATH '
                         '(on Riker: export the Andes TeX Live bin directory)')

    main(**vars(args))
