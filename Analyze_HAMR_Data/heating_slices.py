import sys
import os
import glob
import argparse
import numpy as np
file_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{file_dir}')
import compute_variables as cv
import hamr_read as hr
import analysis as ana
import coordinates as coords
import radiation as rad
from mpi4py import MPI
from mpi4py.util import pkl5
import time as timeit
import gc
import warnings
warnings.filterwarnings('ignore')

# Numerical constants for performance
ONE         = np.float32(1.)
HALF        = np.float32(0.5)
ONE_THIRD   = np.float32(1. / 3.)
FOUR_THIRDS = np.float32(4. / 3.)
FOURPI      = np.float32(4. * np.pi)
EIGHTPI     = np.float32(8. * np.pi)

def main(**kwargs):
    sim       = kwargs.get('sim')
    file_num  = int(kwargs.get('file_num'))
    end_file  = int(kwargs.get('end_file'))
    nslices   = kwargs.get('nslices')
    lowres1   = kwargs.get('lowres1')
    lowres2   = kwargs.get('lowres2')
    lowres3   = kwargs.get('lowres3')
    stride    = kwargs.get('stride')
    r_max     = kwargs.get('r_max')
    reduced   = kwargs.get('reduced')
    restart   = kwargs.get('restart')
    overwrite = kwargs.get('overwrite')
    shared    = kwargs.get('shared')
    title     = kwargs.get('title')
    radiation = kwargs.get('radiation')
    two_temp  = kwargs.get('two_temp')
    RIAF      = kwargs.get('RIAF')
    vargamma  = kwargs.get('vargamma')
    MBH       = np.float32(kwargs.get('MBH'))

    single_file = True if end_file == -1 else False

    # Define constants
    cgs = True if (two_temp or radiation) else False
    if (two_temp or radiation):
        Msun = np.float32(hr.CONSTANTS['Msun'])
        c    = np.float32(hr.CONSTANTS['c'])
        G    = np.float32(hr.CONSTANTS['G'])
        Rg   = G * MBH * Msun / (c * c)
    else:
        c, G, Rg = ONE, ONE, ONE

    if cgs:
        mp   = np.float32(hr.CONSTANTS['mp'])
        x_AB = np.float32(hr.CONSTANTS['X_AB'])
        y_AB = np.float32(hr.CONSTANTS['Y_AB'])

        # Equation 11 in Sadowski+ (2017)
        mu_i = np.float32(4. / (4. * x_AB + y_AB))
        # Equation 10 in Sadowski+ (2017)
        mu_e = np.float32(2. / (1. + x_AB))
        # Given in Kaaz et al. (2024)
        mu_g = np.float32(4. / (6. * x_AB + y_AB + 2.))

        physics_args = {
            'MBH'  : MBH,
            'Rg'   : Rg,
            'c'    : c,
            'kB'   : np.float32(hr.CONSTANTS['kB']),
            'mp'   : mp,
            'x_AB' : x_AB,
            'y_AB' : y_AB,
            'mu_i' : mu_i,
            'mu_e' : mu_e,
            'mi'   : (x_AB + y_AB) * mp,
            'me'   : np.float32(hr.CONSTANTS['me']),
            'mu_g' : mu_g
        }
    else:
        physics_args = {
            'MBH' : MBH,
            'Rg'  : Rg,
            'c'   : c
        }
    physics_args['vargamma'] = vargamma
    physics_args['RIAF']     = RIAF

    # Ensure CONSTANTS are 32-bit floats
    CONSTANTS = {key : np.float32(value) for (key, value) in hr.CONSTANTS.items()}

    # Determine data extraction and save directories
    data_dir = cv.get_data_dir(sim, reduced, shared)
    save_dir = cv.get_save_dir(sim if title == None else title, 
                               'Averages', 'Heating_Slices', reduced=reduced)

    nzeros = len(str(len(glob.glob(os.path.join(data_dir, 'dumps*')))))

    # Total:       Full domain.
    # Disk:        tau_es > 10 and Ti < 1e8 K and ion-electron dominated.
    # Photosphere: tau_es < 10 and Ti < 1e8 K and ion-electron dominated.
    # Thick:       tau_es > 10 and 1e8 K < Ti < 1e9 K & ion-electron dominated.
    # Thin:        tau_es < 1 and 1e8 K < Ti < 1e9 K & ion-electron dominated.
    # Warm:        1 < tau_es < 10 & 1e8 K < Ti < 1e9 K & ion-electron dominated.
    # Jet:         ion fraction < 0.99.
    # Corona:      Ti > 1e9 K (Thin now carries the tau < 1 transition gas).

    # Quantities (quants) for slice integration
    keys = [
        'qdiss',       'qrad',       'qie',
        'qdiss_cor',   'qrad_cor',   'qie_cor',
        'qdiss_warm',  'qrad_warm',  'qie_warm',
        'qdiss_thick', 'qrad_thick', 'qie_thick',
        'qdiss_thin',  'qrad_thin',  'qie_thin',
        'qdiss_phto',  'qrad_phto',  'qie_phto',
        'qdiss_disk',  'qrad_disk',
        'qdiss_jet',   'qrad_jet'
    ]

    keys += ['qdiss_cor_ion', 'qrad_cor_ion']
    keys += ['Vol']

    # Ensure that nodes don't all attempt to make directory at same time
    timeit.sleep(np.random.rand())
    os.makedirs(save_dir, exist_ok=True)

    read_args = {
        'cgs_grid' : cgs,
        'cgs_data' : cgs,
        'coords1D' : True,
        'MBH'      : MBH,
        'lowres1'  : lowres1,
        'lowres2'  : lowres2,
        'lowres3'  : lowres3
    }

    if (r_max != 0.):
        read_args['r_max'] = r_max

    slice_keys = keys

    init_args = {
        'data_dir' : data_dir,
        'save_dir' : save_dir,
        'nslices'  : nslices,
        'restart'  : restart,
        'nzro'     : nzeros,
        'two_temp' : two_temp,
        'radiation': radiation,
        'file_type': 'Heating_Slices'
    }

    comm = pkl5.Intracomm(MPI.COMM_WORLD)
    size = comm.Get_size()
    rank = comm.Get_rank()

    MPI_info = {
        'comm' : comm,
        'size' : size,
        'rank' : rank
    }

    if single_file:
        init_args['file_num'] = file_num

        slices, nphi, iphi_stp = cv.init_slices(keys=slice_keys,
                                                **init_args, **read_args)
        if not restart:
            slices['done'] = False

        run_args = {
            'slices'     : slices,
            'MPI_info'   : MPI_info,
            'read_args'  : read_args,
            'slice_keys' : slice_keys,
            'CONSTANTS'  : CONSTANTS,
            'cgs'        : cgs
        }

        run_parallel_in_phi(**run_args, nphi=nphi, iphi_stp=iphi_stp,
                            **init_args, **physics_args)
    
    else:
        file_list = list(range(file_num, end_file + 1))
        file_list_args = {
            'file_list' : file_list,
            'size'      : size,
            'rank'      : rank,
            'data_dir'  : data_dir,
            'stride'    : stride
        }

        file_list_local = cv.get_file_list_local(**file_list_args)
        if not overwrite:
            sim_title = sim if title == None else title
            averages_dir = cv.user_path + f'/Averages/{sim_title}'
            # Use get_file_list_local as if on rank 0 with 1 core
            existing_slices = cv.get_file_list_local(file_list_local, 1, 0,
                averages_dir, file_type='Heating_Slices', reduced=reduced)
            existing_set = set(existing_slices)
            file_list_local = [f for f in file_list_local if f not in existing_set]
        
        run_args = {
            'file_list_local' : file_list_local,
            'read_args'       : read_args,
            'init_args'       : init_args,
            'MPI_info'        : MPI_info,
            'slice_keys'      : slice_keys,
            'keys'            : keys,
            'CONSTANTS'       : CONSTANTS,
            'cgs'             : cgs
        }

        run_parallel_in_time(**run_args, **physics_args)

def run_parallel_in_time(file_list_local, read_args, init_args, MPI_info,
                         slice_keys, CONSTANTS, cgs, RIAF, **kwargs):
    """Parallelization across dump number. Each rank receives a single dump."""
    data_dir = init_args['data_dir']
    save_dir = init_args['save_dir']
    for file_num in file_list_local:
        init_args['file_num'] = file_num
        slices, nphi, iphi_stp = cv.init_slices(keys=slice_keys,
                                                **init_args, **read_args)
        if not init_args['restart']:
            slices['done'] = False

        batch_args = {
            'data_dir' : data_dir,
            'file_num' : file_num,
            'read_args': read_args,
            'CONSTANTS': CONSTANTS,
            'cgs'      : cgs,
            'two_temp' : init_args['two_temp'],
            'radiation': init_args['radiation'],
            'RIAF'     : RIAF
        }

        nbatch   = init_args['nslices']
        restart  = init_args['restart']
        start_at = cv.resume_offset(slices) if restart else 0
        if start_at >= nphi:
            print(f'File {file_num} already complete; skipping.', flush=True)
            continue

        for batch_num, sel in cv.iter_phi_batches(nphi, iphi_stp,
                                                  start=start_at):
            slices['saved'] = False

            # Staggered start to take pressure off of filesystem
            timeit.sleep(0.05 * MPI_info['rank'] + np.random.rand())

            batch_args.update(sel)

            print(f"[EXTRACTION] rank {MPI_info['rank']:d} file {file_num} "
                  f"batch {batch_num + 1:d}/{nbatch} reading k "
                  f"[{sel['k_min']:d}, {sel['k_max']:d})", flush=True)
            slice_loc, meta = process_batch(**batch_args, **kwargs)

            for key in slice_keys:
                if key in slice_loc:
                    slices[key] += slice_loc[key]

            slices['r']     = meta['r']
            slices['theta'] = meta['theta']
            slices['phi']   = meta['phi']
            slices['dx1']   = meta['dx1']
            slices['dx2']   = meta['dx2']
            slices['dx3']   = meta['dx3']
            slices['rho0']  = meta['rho0']
            cv.record_progress(slices, sel, False, nphi)

            print(f"Finished with batch {batch_num + 1:d} of {nbatch} "
                  f"for file {file_num}", flush=True)

        slices['slice_num_restart'] = batch_num + 1   # legacy, not read
        cv.save_checkpoint(save_dir, file_num, init_args['nzro'], slices)
        MPI_info['comm'].Barrier()
        gc.collect()

        print(f"Done with all slices for file number {file_num}.", flush=True)

def run_parallel_in_phi(slices, nphi, iphi_stp, MPI_info, read_args,
                        data_dir, file_num, slice_keys, save_dir,
                        CONSTANTS, cgs, nslices, restart, nzro,
                        two_temp, radiation, RIAF, **kwargs):
    """Parallel in phi: each rank receives phi-slice of full domain."""
    start_at = cv.resume_offset(slices) if restart else 0

    if start_at >= nphi:
        if (MPI_info['rank'] == 0):
            print(f'File {file_num} already complete through k={start_at:d} '
                  f'of {nphi:d}; nothing to do.', flush=True)
        return

    for slice_num, iphi in enumerate(range(start_at, nphi, iphi_stp)):
        slices['saved'] = False
        k_min = int(iphi)
        k_max = int(iphi + iphi_stp)

        delta_k   = (k_max - k_min) / MPI_info['size']
        k_min_loc = int(k_min + delta_k * MPI_info['rank'])
        k_max_loc = int(k_min + delta_k * (MPI_info['rank'] + 1))

        # Staggered start to take pressure off of filesystem
        timeit.sleep(0.05 * MPI_info['rank'] + np.random.rand())

        batch_args = {
            'data_dir' : data_dir,
            'file_num' : file_num,
            'k_min'    : k_min_loc,
            'k_max'    : k_max_loc,
            'read_args': read_args,
            'CONSTANTS': CONSTANTS,
            'cgs'      : cgs,
            'two_temp' : two_temp,
            'radiation': radiation,
            'RIAF'     : RIAF
        }

        print(f"[EXTRACTION] rank {MPI_info['rank']:d} slice "
              f"{slice_num + 1:d}/{nslices:d} reading k "
              f"[{k_min_loc:d}, {k_max_loc:d}) of {nphi:d}", flush=True)
        slice_loc, meta = process_batch(**batch_args, **kwargs)
        nr, nth = meta['nr'], meta['nth']

        local_buffer = np.zeros((len(slice_keys), nr, nth), dtype=np.float64)
        for i, key in enumerate(slice_keys):
            if key in slice_loc:
                local_buffer[i, :, :] = slice_loc[key]
        global_buffer = None

        print(f"Rank {MPI_info['rank']:d} done analyzing range of k: " +
            f"({k_min_loc:d}, {k_max_loc:d}).", flush=True)

        if (MPI_info['rank'] == 0):
            slices['r']     = meta['r']
            slices['theta'] = meta['theta']
            slices['phi']   = meta['phi']
            slices['dx1']   = meta['dx1']
            slices['dx2']   = meta['dx2']
            slices['dx3']   = meta['dx3']
            slices['rho0']  = meta['rho0']
            global_buffer   = np.zeros_like(local_buffer)

        MPI_info['comm'].Reduce(local_buffer, global_buffer, op=MPI.SUM, root=0)
        del local_buffer

        if (MPI_info['rank'] == 0):
            for i, key in enumerate(slice_keys):
                slices[key] += global_buffer[i, :, :]

            cv.record_progress(slices, {'k_max': k_max}, False, nphi)
            # Legacy field: written for older tooling, no longer read.
            slices['slice_num_restart'] = slice_num + 1
            cv.save_checkpoint(save_dir, file_num, nzro, slices)

            snum = int(slice_num + 1)
            print(f"Finished with slice {snum:d} of {nslices:d} " +
                  f"for file number {file_num}", flush=True)
        MPI_info['comm'].Barrier()
        gc.collect()

    print(f"Done with all slices for file number {file_num}.", flush=True)

def integrate_theta(q, gcov22, dx2):
    """Optical depth to a cell: integrate q along theta from the nearer pole."""
    qdth       = q * np.sqrt(gcov22) * dx2
    int_qdth_N = np.cumsum(qdth, axis=-2)
    int_qdth_S = np.cumsum(qdth[:, :, ::-1, :], axis=-2)[:, :, ::-1, :]
    return np.minimum(int_qdth_N, int_qdth_S)

def process_batch(data_dir, file_num, read_args,
                  CONSTANTS, cgs, two_temp, radiation,
                  k_min=None, k_max=None, **kwargs):
    """Calculates heating slice quantities for a single slice in phi."""
    MBH = kwargs.get('MBH')
    Rg  = kwargs.get('Rg')
    c   = kwargs.get('c')

    if cgs:
        kB   = kwargs.get('kB')
        mp   = kwargs.get('mp')
        x_AB = kwargs.get('x_AB')
        y_AB = kwargs.get('y_AB')
        mu_i = kwargs.get('mu_i')
        mu_e = kwargs.get('mu_e')
        mi   = kwargs.get('mi')
        me   = kwargs.get('me')
        mu_g = kwargs.get('mu_g')

    vargamma = kwargs.get('vargamma')
    RIAF     = kwargs.get('RIAF')

    # read_args is copied, not mutated.
    read_args = dict(read_args)
    read_args['k_min'] = k_min
    read_args['k_max'] = k_max

    H = hr.Read(data_dir, **read_args)
    H.read_grid(file_num, direct=True)
    H.read_prims(file_num, skip_read_params=True)

    acc_class_args = {
        'grid'      : H.grid,
        'data'      : H.data,
        'pars'      : H.params,
        'CONSTANTS' : CONSTANTS, # float32 constants
        'cgs'       : cgs,
        'MBH'       : MBH,
        'radiation' : radiation
    }

    class_args = {
        'pars'      : H.params,
        'CONSTANTS' : CONSTANTS, # float32 constants
        'cgs'       : cgs
    }

    coords_args = class_args.copy()
    coords_args['MBH'] = MBH

    # Initialize Accretion class
    Acc = ana.Accretion(**acc_class_args)
    # Initialize Coordinates class
    Coords = coords.Coordinates(**H.grid, **coords_args)
    # Initialize Fluid class
    Fluid = ana.Fluid(**class_args)
    # Initialize Field class
    Field = ana.Field(**class_args)
    # Initialize Radiation class
    Radi  = rad.Radiation(**class_args)

    # Calculate sigma (3D)
    b  = Field.calc_b(**H.data, **H.grid, cpp=True)
    b2 = Field.calc_b2(b=b, **H.data, **H.grid, cpp=True)
    del b

    slice_loc = {}

    # Calculate gas pressure
    if two_temp and vargamma:
        pgas = Fluid.calc_pgas(**H.data)
    else:
        pgas      = hr.Tools.zeroNd(H.data['u_gas'].shape, 1)
        gamma_adi = np.float32(H.params['gam'])
        np.multiply(H.data['u_gas'], (gamma_adi - ONE), out=pgas)

    # Calculate ion fraction
    if ('tr1' in H.data and 'tr2' in H.data):
        tr1, tr2 = H.data['tr1'], H.data['tr2']
        ion_frac = (tr1 > tr2) * (tr1 > 0.) * ((1. - np.nan_to_num((tr2/tr1))))
    else:
        ion_frac = 1.
    
    if (radiation or two_temp):
        # Need uu_t / c for cooling rates
        uu_t = np.einsum('ij...,j...->i...', H.grid['gcov'], H.data['uu']/c)[0]

    # Deallocate magnetic field in the lab frame, u_rad, and 
    # radiation 4-momentum as well as metric inverse
    H.data['B']     = H.data['rho']
    H.data['u_rad'] = H.data['rho']
    H.grid['gcon']  = H.data['rho']
    if (radiation): 
        H.data['uu_rad'] = H.data['rho']

    opacities = dict.fromkeys(['electron_scattering'])
    opacity_args        = class_args.copy()
    opacity_args['XRB'] = True
    OpacityClass = rad.RIAF_Opacity if RIAF else rad.Opacity
    Opac         = OpacityClass(opacities, **H.data, **opacity_args)
    kappa_es = Opac.opacities['electron_scattering']
    tau_es   = Rg * integrate_theta(ion_frac * kappa_es * H.data['rho'], 
                                    H.grid['gcov'][2, 2], H.params['dx2'])

    disk = (tau_es > 10.) * (H.data['Ti'] < 1.e8)
    phto = (tau_es < 10.) * (H.data['Ti'] < 1.e8)
    thic = (tau_es > 10.) * (H.data['Ti'] > 1.e8) * (H.data['Ti'] < 1.e9)
    warm = (tau_es < 10.) * (tau_es > 1.) * (H.data['Ti'] > 1.e8) * (H.data['Ti'] < 1.e9)
    thin = (tau_es < 1.)  * (H.data['Ti'] > 1.e8) * (H.data['Ti'] < 1.e9)
    jet  = (ion_frac < 0.99)
    cora = ~disk * ~warm * ~phto * ~thic
    
    # Deallocate metric
    H.grid['gcov'] = H.data['rho']

    delta_e = Fluid.calc_delta_e(**H.data, **H.grid, b2=b2, pgas=pgas) if two_temp else 1.

    # Dissipation/heating rate
    if 'dissipation' in H.data:
        qdiss = H.data['dissipation']
        slice_loc['qdiss']       = Acc.ph_sum(qdiss,                   weight=-uu_t)[0]
        slice_loc['qdiss_cor']   = Acc.ph_sum(qdiss * ion_frac * cora, weight=-uu_t)[0]
        slice_loc['qdiss_warm']  = Acc.ph_sum(qdiss * ion_frac * warm, weight=-uu_t)[0]
        slice_loc['qdiss_thick'] = Acc.ph_sum(qdiss * ion_frac * thic, weight=-uu_t)[0]
        slice_loc['qdiss_thin']  = Acc.ph_sum(qdiss * ion_frac * thin, weight=-uu_t)[0]
        slice_loc['qdiss_phto']  = Acc.ph_sum(qdiss * ion_frac * phto, weight=-uu_t)[0]
        slice_loc['qdiss_disk']  = Acc.ph_sum(qdiss * ion_frac * disk, weight=-uu_t)[0]
        slice_loc['qdiss_jet']   = Acc.ph_sum(qdiss * jet,             weight=-uu_t)[0]

        delta_e = Fluid.calc_delta_e(**H.data, **H.grid, b2=b2, pgas=pgas) 
        slice_loc['qdiss_cor_ion'] = Acc.ph_sum(
            (1. - delta_e) * qdiss * ion_frac * cora, weight=-uu_t)[0] 
        del qdiss
    else:
        zero_keys = [
            'qdiss', 'qdiss_cor', 'qdiss_warm', 'qdiss_thick', 'qdiss_thin', 
            'qdiss_phto', 'qdiss_disk','qdiss_jet', 'qdiss_cor_ion'
        ]
        for key in zero_keys:
            slice_loc[key] = 0.

    # Radiation source term/cooling rate
    if 'rad_src' in H.data:
        qrad = H.data['rad_src']
        slice_loc['qrad']       = Acc.ph_sum(-qrad)[0]
        slice_loc['qrad_cor']   = Acc.ph_sum(-qrad * ion_frac * cora)[0]
        slice_loc['qrad_warm']  = Acc.ph_sum(-qrad * ion_frac * warm)[0]
        slice_loc['qrad_thick'] = Acc.ph_sum(-qrad * ion_frac * thic)[0]
        slice_loc['qrad_thin']  = Acc.ph_sum(-qrad * ion_frac * thin)[0]
        slice_loc['qrad_phto']  = Acc.ph_sum(-qrad * ion_frac * phto)[0]
        slice_loc['qrad_disk']  = Acc.ph_sum(-qrad * ion_frac * disk)[0]
        slice_loc['qrad_jet']   = Acc.ph_sum(-qrad * jet            )[0]
        
        slice_loc['qrad_cor_ion'] = Acc.ph_sum(
            (1. - delta_e) * -qrad * ion_frac * cora)[0]
        del qrad
    else:
        zero_keys = [
            'qrad', 'qrad_cor', 'qrad_warm', 'qrad_thick', 'qrad_thin', 
            'qrad_phto', 'qrad_disk', 'qrad_jet', 'qrad_cor_ion'
        ]
        for key in zero_keys:
            slice_loc[key] = 0.

    # Coulomb collisional energy exchange rate
    if two_temp:
        non_rel = (H.data['Ti'] < 1.e12) * (H.data['Te'] < 1.e10) * (H.data['Te'] > 1.e4)
        qie = Fluid.calc_qie(**H.data, cpp=True, cooling=True) * non_rel
        slice_loc['qie']       = Acc.ph_sum(qie,                   weight=-uu_t)[0]
        slice_loc['qie_cor']   = Acc.ph_sum(qie * ion_frac * cora, weight=-uu_t)[0]
        slice_loc['qie_warm']  = Acc.ph_sum(qie * ion_frac * warm, weight=-uu_t)[0]
        slice_loc['qie_thick'] = Acc.ph_sum(qie * ion_frac * thic, weight=-uu_t)[0]
        slice_loc['qie_thin']  = Acc.ph_sum(qie * ion_frac * thin, weight=-uu_t)[0]
        slice_loc['qie_phto']  = Acc.ph_sum(qie * ion_frac * phto, weight=-uu_t)[0]
    else:
        zero_keys = [
            'qie', 'qie_cor', 'qie_warm', 'qie_thick', 'qie_thin', 'qie_phto'
        ]
        for key in zero_keys:
            slice_loc[f'{key}'] = 0.
    
    slice_loc['Vol'] = Acc.ph_sum(np.ones_like(H.data['rho']))[0]

    # Deallocate memory before MPI gather  
    H.data['dissipation'] = None
    H.data['rad_src']     = None
    H.data['Ti']    = None
    H.data['Te']    = None
    H.data['uu']    = None
    H.grid['gdet']  = None
    H.grid['gcov']  = None
    H.grid['dxdxp'] = None

    H.block = None
    H.data['rho']   = None
    del uu_t, disk, thic, warm, jet, cora, delta_e, b2, pgas

    r_1D  = H.grid['r'][0, :, 0, 0] / Rg
    th_1D = H.grid['theta'][0, 0, :, 0]

    coords_data = {
        'r'     : r_1D,
        'theta' : th_1D,
        'phi'   : H.grid['phi'][0, 0, 0, :],
        'dx1'   : H.params['dx1'],
        'dx2'   : H.params['dx2'],
        'dx3'   : H.params['dx3'],
        'rho0'  : H.params['density_scale'],
        'nr'    : len(r_1D),
        'nth'   : len(th_1D)
    }

    del Acc, Coords, Fluid, Field, Radi

    return slice_loc, coords_data

if __name__ == '__main__':
    parser  = argparse.ArgumentParser(
                        description="""Calculate 2D heating slices. 
                        If --end_file is supplied, parallelization is 
                        done in time (each dump is processed by a 
                        separate MPI rank). Otherwise, ranks 
                        parallelize phi slices of a single dump.""")
    parser.add_argument('sim', type=str, help = """simulation name""")
    parser.add_argument('file_num', type=int, help = """dump number""")
    parser.add_argument('--end_file', type=int, required=False,
                        default=-1, help = """dump number
                        of end file in slice extraction.""")
    parser.add_argument('--nslices', type=int, required=False,
                        default=1,
                        help="""number of slices in phi
                        used to load the data""")
    parser.add_argument('--lowres1', type=int, default=1,
                        required=False,
                        help = """downsampling parameter in x1""")
    parser.add_argument('--lowres2', type=int, default=1,
                        required=False,
                        help = """downsampling parameter in x2""")
    parser.add_argument('--lowres3', type=int, default=1,
                        required=False,
                        help = """downsampling parameter in x3""")
    parser.add_argument('--stride', type=int, default=1,
                        required=False,
                        help = """downsampling parameter in dump number
                        only relevant if --end_file is supplied.""")
    parser.add_argument('--r_max', type=float, default=0.,
                        required=False,
                        help = """radial extent in Rg (default: R_max)""")
    parser.add_argument('--radiation', action=argparse.BooleanOptionalAction,
                        default=True,
                        help="""boolean to determine if radiation quantities
                        should be included in slice extraction.""")
    parser.add_argument('--two_temp', action=argparse.BooleanOptionalAction,
                        default=True,
                        help="""boolean to determine if two-temperature
                        physics should be included in slice extraction.""")
    parser.add_argument('--RIAF', action=argparse.BooleanOptionalAction,
                        default=False,
                        help="""boolean to determine if RIAF opacities
                        should be used for synchrotron
                        (applies to older data sets).""")
    parser.add_argument('--cooling', action=argparse.BooleanOptionalAction,
                        default=True,
                        help="""boolean to determine if cooling rates
                        (qie, qIC, qemi) should be included.""")
    parser.add_argument('--vargamma', action=argparse.BooleanOptionalAction,
                        default=False,
                        help="""boolean to determine if variable gamma
                        should be used for ion/electron energy/pressure.""")
    parser.add_argument('--MBH', type=float, default=10.,
                        required=False,
                        help = """black hole mass in Msun (default: 10)""")
    parser.add_argument('--reduced', action='store_true', required=False,
                        help="""boolean to determine if slice extraction
                        should be done on reduced data.""")
    parser.add_argument('--restart', action='store_true', required=False,
                        help="""boolean set to determine if slice
                        integration should continue from last slice_num""")
    parser.add_argument('--overwrite', action=argparse.BooleanOptionalAction,
                        default=True,
                        help="""boolean to determine if existing slice file
                        should be overwritten. Only relevant if --end_file
                        is supplied as a command-line argument.""")
    parser.add_argument('--shared', action='store_true', required=False,
                        help="""boolean set to determine if proj-shared
                        should be used as the location of the data directory""")
    parser.add_argument('--title', type=str, required=False, default=None,
                        help="""title of simulation used for Averages directory
                        if different from the simulation title in proj-shared""")
    args = parser.parse_args()
    main(**vars(args))