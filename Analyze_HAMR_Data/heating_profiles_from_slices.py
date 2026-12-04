import sys
import os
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

def main(**kwargs):
    sim       = kwargs.get('sim')
    start_file= int(kwargs.get('start_file'))
    end_file  = int(kwargs.get('end_file'))
    reduced   = kwargs.get('reduced')

    averages_dir = cv.user_path + f'/Averages/{sim}'
    save_dir = cv.get_save_dir(sim, 'Averages', 'Heating_Profiles', reduced=reduced)

    htg_keys    = ['diss', 'rad', 'ie']
    region_keys = ['tot', 'cor', 'warm', 'thick', 'thin', 'phto', 'disk', 'jet'] 

    keys = []
    for htg_key in htg_keys:
        for region_key in ['tot', 'cor', 'warm', 'thick', 'thin', 'phto']:
            key = f'q{htg_key}' if region_key == 'tot' else f'q{htg_key}_{region_key}'
            keys.append(key)
    
    for htg_key in ['diss', 'rad']:
        for region_key in ['disk', 'jet']:
            key = f'q{htg_key}' if region_key == 'tot' else f'q{htg_key}_{region_key}'
            keys.append(key)

    prof_keys = keys.copy()
    for htg_key in htg_keys:
        prof_keys[prof_keys.index(f'q{htg_key}')] = f'q{htg_key}_tot'

    # Ensure that nodes don't all attempt to make directory at same time
    timeit.sleep(np.random.rand())
    os.makedirs(save_dir, exist_ok=True)

    file_info = {
        'averages_dir' : averages_dir,
        'file_number'  : -1,
        'start_file'   : start_file,
        'end_file'     : end_file,
        'reduced'      : reduced
    }

    Slice  = cv.Heating_Slices()
    fnums  = Slice.get_fnums(**file_info)
    fnums.sort()
    nzeros = len(str(fnums[-1]))

    comm = pkl5.Intracomm(MPI.COMM_WORLD)	
    size = comm.Get_size()
    rank = comm.Get_rank()

    file_list_local = cv.get_file_list_local(fnums, size, rank, averages_dir, 
                                             file_type='Heating_Slices',
                                             reduced=reduced)

    for file_num in file_list_local:
        profiles = dict.fromkeys(prof_keys)
        
        file_info = {
            'averages_dir' : averages_dir,
            'file_number'  : file_num,
            'start_file'   : -1,
            'end_file'     : -1,
            'reduced'      : reduced
        }
    
        Slice  = cv.Heating_Slices()
        fnums  = Slice.get_fnums(**file_info)

        slice_args = {
            'averages_dir' : averages_dir,
            'fnums'        : fnums,
            'keys'         : keys + ['Vol', 'dx1', 'dx2', 'r', 't'],
            'reduced'      : reduced
        }
        slices   = Slice.load_slices(**slice_args)
        dx2      = slices[f'{file_num}']['dx2']
        res_str  = 'Reduced_Resolution' if reduced else 'Full_Resolution'
        file_str = f'Capture_Fraction/Capture_Fraction_{file_num}.npz'
        captured = dict(np.load(f'{averages_dir}/{res_str}/{file_str}', allow_pickle=True))
        mask     = captured['mask']

        for key, prof_key in zip(keys, prof_keys):
            profiles[prof_key] = np.sum(slices[f'{file_num}'][key] * dx2, axis=-1)
            okey = f'{prof_key}_out'
            profiles[okey] = np.sum(slices[f'{file_num}'][key] * (~mask) * dx2, axis=-1)

        profiles['Vol']     = np.sum(slices[f'{file_num}']['Vol'] * dx2, axis=-1)
        profiles['Vol_out'] = np.sum(slices[f'{file_num}']['Vol'] * (~mask) * dx2, axis=-1)
         
        profiles['dx1'] = slices[f'{file_num}']['dx1']
        profiles['r']   = slices[f'{file_num}']['r']
        profiles['t']   = slices[f'{file_num}']['t']

        fnum_str = str(file_num).zfill(nzeros)
        np.savez(save_dir + f'/Heating_Profiles_{fnum_str}', **profiles)

if __name__ == '__main__':
    parser  = argparse.ArgumentParser(
                        description="""Calculate 1D profiles for all 
                        heating diagnostics from 2D slices.""")
    parser.add_argument('sim', type=str, help = """simulation name""")
    parser.add_argument('start_file', type=int, help = """dump number
                        of start file in profile extraction""")
    parser.add_argument('end_file', type=int, help = """dump number
                        of end file in profile extraction""")
    parser.add_argument('--reduced', action='store_true', required=False,
                        help="""boolean to determine if profile extraction
                        should be done on reduced data.""")
    args = parser.parse_args()
    main(**vars(args))