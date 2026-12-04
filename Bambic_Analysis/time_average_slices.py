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
import time as timeit

def main(**kwargs):
    sim       = kwargs.get('sim')
    start_file= int(kwargs.get('start_file'))
    end_file  = int(kwargs.get('end_file'))
    reduced   = kwargs.get('reduced')
    shared    = kwargs.get('shared')
    title     = kwargs.get('title')
    radiation = kwargs.get('radiation')
    two_temp  = kwargs.get('two_temp')
    slice_title = kwargs.get('slice_title')

    # Determine data extraction and save directories
    data_dir  = cv.get_data_dir(sim, reduced, shared)
    slice_dir = cv.get_save_dir(sim if title == None else title, 
                               'Averages', 'Slices', reduced=reduced)
    save_dir  = cv.get_save_dir(sim if title == None else title, 
                               'Averages', 'Time_Averaged_Slices', 
                               reduced=reduced)
    os.makedirs(save_dir, exist_ok=True)

    # Quantities (quants) for slice averaging
    keys = [
        'rho', 'Ti', 'Pmag', 'Pthm'
    ]
    if (two_temp and radiation):
        keys     += ['Te', 'Prad', 'Eion', 'Eelc', 'qie', 'qIC', 'qemi']
    elif (radiation and not two_temp):
        keys     += ['Prad']

    # Energy fluxes (vectors)
    flux_keys = [
        'THD_tR', 'THD_tz', 'TEM_tR', 'TEM_tz', 'Be'
    ]

    # Vectors (4-velocity, 3-velocity, 4-magnetic field, and 
    # radiation 4-momentum)
    vec_keys = [
        'uR',   'uphi',  'uz',
        'u_R',  'u_phi', 'u_z',
        'wuR',  'wuphi', 'wuz',
        'vR',   'vphi',  'vz', 
        'bR',   'bphi',  'bz',
        'b_R',  'b_phi', 'b_z'
    ]
    if (radiation):
        vec_keys  += ['uR_rad', 'uphi_rad', 'uz_rad']
        flux_keys += ['R_tR', 'R_tz', 'R_tt', 'Be_Rad']

    rhovec_keys = ['rhouR', 'rhouphi', 'rhouz']

    # Load in the slices for the requested file numbers
    fnums  = list(range(start_file, end_file + 1))
    missing_files = [2039, 2061, 2062, 2105, 2137]
    for missing_file in missing_files:
        if missing_file in fnums:
            fnums.remove(missing_file)

    slices = load_slices(slice_dir, fnums)

    slices_averaged = {}

    # No sigma cuts 
    for key in keys + vec_keys + flux_keys:
        slices_averaged[f'{key}'] = time_avg(f'{key}', slices, vol=True)
    
    # With sigma cuts 
    for key in rhovec_keys:
        slices_averaged[f'{key}'] = time_avg(f'{key}', slices, vol_sigma_cut=True)
        slices_averaged[f'{key}'] = slices_averaged[f'{key}'] / slices_averaged['rho']

    slices_averaged['rhokappa']   = time_avg('rhokappa', slices, vol_sigma_cut=True)

    slices_averaged['r']     = slices[f'{fnums[-1]}']['r']
    slices_averaged['theta'] = slices[f'{fnums[-1]}']['theta']
    slices_averaged['phi']   = slices[f'{fnums[-1]}']['phi']

    slices_averaged['dx1'] = slices[f'{fnums[-1]}']['dx1']
    slices_averaged['dx2'] = slices[f'{fnums[-1]}']['dx2']
    slices_averaged['dx3'] = slices[f'{fnums[-1]}']['dx3']

    # Volumes 
    slices_averaged['Vol']           = time_avg('Vol', slices)
    slices_averaged['Vol_sigma_cut'] = time_avg('Vol_sigma_cut', slices)

    # Files (for weighted averages)
    slices_averaged['fnums'] = fnums

    print("Saving data ...", flush=True)
    np.savez(save_dir + f'/Slices_{slice_title}', **slices_averaged)
    print(f"All done with files {start_file} to {end_file}.", flush=True)

def load_slices(slices_dir, fnums, **kwargs):
    reduced    = kwargs.get('reduced', False)
    print(f"Loading from {slices_dir}...", flush=True)
    slcs = glob.glob("Slices*", root_dir=slices_dir) 
    slice_nums = [int(slice_name.strip('Slices_').strip('.npz')) for slice_name in slcs]
    slice_nums.sort()
    nzeros    = len(str(slice_nums[-1]))
    if 'slices' not in kwargs:
        slices = {}
    else:
        slices = kwargs.get('slices')
    for fnum in fnums:
        slice_file = f'{slices_dir}/Slices_%s.npz' %str(fnum).zfill(nzeros)
        if not kwargs.get('keys', False):
            slices[f'{fnum}'] = np.load(slice_file)
        else:
            if 'slices' not in kwargs:
                slices[f'{fnum}'] = {}
            for key in kwargs.get('keys'):
                 slices[f'{fnum}'][f'{key}'] = np.load(slice_file)[f'{key}']
    return slices

def time_avg(quant, slices, **kwargs):
    if 'fnums' not in kwargs:
        fnums = slices.keys()
    else:
        fnums = kwargs.get('fnums')
    q_avg = np.zeros(slices[next(iter(slices))]['rho'].shape)
    for fnum in fnums:
        print(f"Summing file number {fnum}...", flush=True)
        if kwargs.get('vol', False):
            q_avg += (slices[f'{fnum}'][f'{quant}'] / slices[f'{fnum}']['Vol']) / len(fnums)
        elif kwargs.get('vol_sigma_cut', False):
            q_avg += (slices[f'{fnum}'][f'{quant}'] / slices[f'{fnum}']['Vol_sigma_cut']) / len(fnums)
        else:
            q_avg += slices[f'{fnum}'][f'{quant}'] / len(fnums)
    return q_avg

if __name__ == '__main__':
    parser  = argparse.ArgumentParser(
                        description="""Calculate 2D slices for all 
                        simulation outputs.""")
    parser.add_argument('sim', type=str, help = """simulation name""")
    parser.add_argument('start_file', type=int, help = """dump number
                        of start file in profile extraction""")
    parser.add_argument('end_file', type=int, help = """dump number
                        of end file in profile extraction""")
    parser.add_argument('--slice_title', type=str, required=False, default=None, 
                        help="""title used to save time-averaged slice""")
    parser.add_argument('--radiation', action=argparse.BooleanOptionalAction,
                        default=True, 
                        help="""boolean to determine if radiation quantities
                        should be included in slice extraction.""")
    parser.add_argument('--two_temp', action=argparse.BooleanOptionalAction,
                        default=True, 
                        help="""boolean to determine if two-temperature 
                        physics should be included in slice extraction.""")  
    parser.add_argument('--reduced', action='store_true', required=False,
                        help="""boolean to determine if profile extraction
                        should be done on reduced data.""")
    parser.add_argument('--shared', action='store_true', required=False, 
                        help="""boolean set to determine if proj-shared 
                        should be used as the location of the data directory""")
    parser.add_argument('--title', type=str, required=False, default=None, 
                        help="""title of simulation used for Averages directory
                        if different from the simulation title in proj-shared""")
    args = parser.parse_args()
    main(**vars(args))