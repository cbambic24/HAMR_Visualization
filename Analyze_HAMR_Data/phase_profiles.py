"""Mass-weighted radial profiles of the hot (T_i > T_split), cold (T_i < T_split) and total gas with sigma < sigma_cut:

    <q>_ph(r) = sum_{theta,phi} rho q sqrt(-g) dx2 dx3 [sigma < sigma_cut][ph]
              / sum_{theta,phi} rho sqrt(-g) dx2 dx3 [sigma < sigma_cut][ph]

for q = rho, P_mag = b^2/8pi, P_gas = (gam - 1) u_gas, P_rad = u_rad/3, T_i, T_e, with sigma = b^2/(4 pi rho c^2).
The dump is read block-by-block; each block is summed onto the global r grid by AccretionBK.thph_sum. The numerators
(num_<q>_<ph>) and denominators (mass_<ph>) are saved with the profiles; where mass_<ph> = 0 the profile is 0/0 = NaN.
"""
import sys
import os
import argparse
import numpy as np
file_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{file_dir}')
import compute_variables as cv
import hamr_read as hr
import analysis as ana
from mpi4py import MPI

# Numerical constants for performance
THREE   = np.float32(3.)
FOURPI  = np.float32(4. * np.pi)
EIGHTPI = np.float32(8. * np.pi)

QUANTITIES = ['rho', 'Pmag', 'Pgas', 'Prad', 'Ti', 'Te']
PHASES     = ['total', 'hot', 'cold']

def main(**kwargs):
    sim       = kwargs.get('sim')
    file_num  = kwargs.get('file_num')
    r_max     = kwargs.get('r_max')
    sigma_cut = kwargs.get('sigma_cut')
    T_split   = kwargs.get('T_split')
    MBH       = np.float32(kwargs.get('MBH'))
    reduced   = kwargs.get('reduced')
    shared    = kwargs.get('shared')
    title     = kwargs.get('title')
    blocks_per_batch = kwargs.get('blocks_per_batch')

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    data_dir = cv.get_data_dir(sim, reduced, shared)
    save_dir = cv.get_save_dir(sim if title == None else title,
                               'Averages', 'Phase_Profiles', reduced=reduced)

    CONSTANTS = {k : np.float32(v) for k, v in hr.CONSTANTS.items()}
    c         = float(hr.CONSTANTS['c'])
    read_args = {
        'cgs_grid' : True,
        'cgs_data' : True,
        'coords1D' : True,
        'MBH'      : MBH,
        'lowres1'  : 1,
        'lowres2'  : 1,
        'lowres3'  : 1,
        'r_max'    : r_max
    }
    cut_args = {
        'sigma_cut' : np.float32(sigma_cut),
        'T_split'   : T_split,
        'c'         : c
    }

    H  = hr.Read(data_dir, **read_args)
    H.read_params(file_num)
    nb = int(H.params['n_active_total'])

    # Sum the numerators and denominators over the batches; each rank reads its share of every batch
    acc = None
    for batch_num, batch_sel in cv.iter_block_batches(nb, blocks_per_batch):
        rank_sel = cv.split_batch(batch_sel, rank, size)
        if rank_sel['end_block'] > rank_sel['start_block']:
            out, r, t = process_batch(data_dir, file_num, read_args, rank_sel['start_block'],
                                      rank_sel['end_block'], CONSTANTS, **cut_args)
            if acc is None:
                acc = {k : np.zeros_like(v) for k, v in out.items()}
            for k, v in out.items():
                acc[k] += v
        if rank == 0:
            print(f'batch {batch_num + 1} of {(nb + blocks_per_batch - 1) // blocks_per_batch}', flush=True)

    total = {}
    for k in acc:
        total[k] = np.zeros_like(acc[k])
        comm.Reduce(acc[k], total[k], op=MPI.SUM, root=0)
    if rank != 0:
        return

    profiles = {
        'r'         : r,
        't'         : t,
        'fnum'      : file_num,
        'sigma_cut' : sigma_cut,
        'T_split'   : T_split
    }
    profiles.update(total)
    for ph in PHASES:
        for q in QUANTITIES:
            profiles[f'{q}_{ph}'] = total[f'num_{q}_{ph}'] / total[f'mass_{ph}']

    os.makedirs(save_dir, exist_ok=True)
    out_file = f'{save_dir}/Phase_Profiles_{file_num}.npz'
    np.savez(out_file, **profiles)
    print(f'Saved {out_file}', flush=True)

def process_batch(data_dir, file_num, read_args, start_block, end_block, CONSTANTS, **kwargs):
    """theta-phi sums of rho and rho q per phase for blocks [start_block, end_block), on the global r grid."""
    sigma_cut = kwargs.get('sigma_cut')
    T_split   = kwargs.get('T_split')
    c         = kwargs.get('c')

    block_args = {
        'by_block'    : True,
        'start_block' : start_block,
        'end_block'   : end_block
    }
    H = hr.Read(data_dir, **read_args, **block_args)
    H.read_grid(file_num, direct=True)
    H.read_prims(file_num, skip_read_params=True)
    for k in ['tr1', 'tr2', 'dissipation', 'rad_src', 'uu_rad']:
        if k in H.data:
            H.data[k] = None

    Acc = ana.AccretionBK(grid=H.grid, data=H.data, pars=H.params, CONSTANTS=CONSTANTS, cgs=True,
                          MBH=read_args['MBH'], radiation=True, amr=H.amr, amr_info=H.amr_info, unfold=True,
                          lowres1=H.lowres1, lowres2=H.lowres2, lowres3=H.lowres3)
    Field = ana.Field(pars=H.params, CONSTANTS=CONSTANTS, cgs=True)
    b     = Field.calc_b(**H.data, **H.grid, cpp=True)
    b2    = Field.calc_b2(b=b, **H.data, **H.grid, cpp=True)
    del b

    rho   = H.data['rho']
    sigma = (b2 / FOURPI) / (rho * np.float32(c * c))
    q = {
        'rho'  : rho,
        'Pmag' : b2 / EIGHTPI,
        'Pgas' : H.data['u_gas'] * np.float32(H.params['gam'] - 1.),
        'Prad' : H.data['u_rad'] / THREE,
        'Ti'   : H.data['Ti'],
        'Te'   : H.data['Te']
    }

    out = {}
    for ph in PHASES:
        cut = {
            'sigma_cut' : sigma_cut,
            'sigma'     : sigma,
            'dtype'     : np.float64
        }
        if ph != 'total':
            cut['Temp_cut'] = T_split
            cut['hot']      = (ph == 'hot')
            cut['cold']     = (ph == 'cold')
        out[f'mass_{ph}'] = np.asarray(Acc.thph_sum(rho, **cut)[0], np.float64)
        for k, v in q.items():
            out[f'num_{k}_{ph}'] = np.asarray(Acc.thph_sum(v, weight=rho, **cut)[0], np.float64)

    r1, _ = H.global_coords1D()
    return out, np.asarray(r1, np.float64), float(H.params['t'])

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
                        description="""Mass-weighted radial profiles of the hot, cold and total
                        gas below a magnetization cut, read block-by-block.""")
    parser.add_argument('sim', type=str, help = """simulation name""")
    parser.add_argument('file_num', type=int, help = """dump number""")
    parser.add_argument('--r_max', type=float, required=False, default=40.,
                        help = """radial extent in Rg""")
    parser.add_argument('--sigma_cut', type=float, required=False, default=3.,
                        help = """only cells with sigma < sigma_cut are summed""")
    parser.add_argument('--T_split', type=float, required=False, default=1.e8,
                        help = """ion temperature (K) separating the hot and cold phases""")
    parser.add_argument('--MBH', type=float, required=False, default=10.,
                        help = """black hole mass in Msun""")
    parser.add_argument('--blocks_per_batch', type=int, required=False, default=400,
                        help = """blocks read per batch (all ranks together)""")
    parser.add_argument('--reduced', action='store_true', required=False,
                        help = """use the reduced data""")
    parser.add_argument('--shared', action='store_true', required=False,
                        help = """use proj-shared as the location of the data directory""")
    parser.add_argument('--title', type=str, required=False, default=None,
                        help = """title of simulation used for Averages directory
                        if different from the simulation title in proj-shared""")
    args = parser.parse_args()
    main(**vars(args))
