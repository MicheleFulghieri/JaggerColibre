"""Driver for sightline analyses.
   Native mode (legacy): summarise the native COLIBRE LOS files (--list, --file, --los, --save).
   Snapshot mode (--snap): read the gas of a snapshot for our own sightlines."""

import os
import argparse

import numpy as np
from astropy import constants as const

from colibre_io import DEFAULT_SNAP_DIR
from los_io import LOS_DIR, los_catalogue, read_gas, read_sightline
from sightlines import select_particles, deposit, optical_depth, find_absorbers, absorber_class, random_sightlines, SIGMA_LYA, ABS_EDGES, ABS_NAMES, C_KMS, DV_WIN
from sph_kernel import column_tables
from weighted_stats import weighted_percentiles

MSUN_G = const.M_sun.cgs.value      # g
M_H_G  = const.m_p.cgs.value        # g, proton mass (H atom mass to 0.05%)

def parse_args():
    p = argparse.ArgumentParser(description="Sightline analyses: native COLIBRE LOS files or own sightlines from snapshots")
    p.add_argument("--file",   type=int, default=51, help="LOS output number (51 -> los_0051.hdf5, z = 5.02)")
    p.add_argument("--list",   action="store_true", help="list the LOS files in 4 <= z <= 5.5 and exit")
    p.add_argument("--los",    type=int, nargs="+", default=[0], help="one or more sightline indices (0-104)")
    p.add_argument("--save",   default=None, help="text file for the summary table (optional)")
    p.add_argument("--snap",   type=int, default=None, help="snapshot number: build own sightlines from this snapshot")
    p.add_argument("--run",    default="L0025N0188/Thermal", help="run directory relative to the COLIBRE Runs folder")
    p.add_argument("--axis",   type=int, choices=[0, 1, 2], default=2, help="sightline direction (0 = x, 1 = y, 2 = z)")
    p.add_argument("--xy",     type=float, nargs=2, default=[5.0, 5.0], help="sightline position on the two perpendicular axes [cMpc]")
    p.add_argument("--nlines", type=int,   default=None,   help="number of random sightlines (with --snap)")
    p.add_argument("--seed",   type=int,   default=42,     help="random seed of the sightline positions")
    p.add_argument("--dv-win", type=float, default=DV_WIN, help="absorber half window [km/s]")
    p.add_argument("--out",    type=str,   default=".",    help="output directory")
    return p.parse_args()

def summarise_sightline(filename, index):
    """Geometry and hydrogen content of one sightline, as a dictionary of numbers (one table row)."""
    los = read_sightline(filename, index)

    # Geometry: impact parameter in units of the smoothing length (periodic box)
    ax_x, ax_y, ax_z = los["axes"]
    cm_per_cMpc = los["unit_length"] * los["a"]
    box = los["box_cMpc"] * cm_per_cMpc
    dx  = los["pos"][:, ax_x] - los["xpos_cMpc"] * cm_per_cMpc
    dy  = los["pos"][:, ax_y] - los["ypos_cMpc"] * cm_per_cMpc
    dx -= box * np.round(dx / box)
    dy -= box * np.round(dy / box)
    b_over_h = np.hypot(dx, dy) / los["h"]

    # Hydrogen
    X_H     = los["X"][:, los["element_names"].index("Hydrogen")]
    f_HI    = los["species"][:, los["species_names"].index("HI")]
    m       = los["mass"] / MSUN_G
    n_H     = X_H * los["rho"] / M_H_G
    m_HI    = f_HI * X_H * m
    m_HI_eq = los["m_HI_eq"] / MSUN_G
    with np.errstate(divide="ignore", invalid="ignore"):
        log_nH, log_T = np.log10(n_H), np.log10(los["T"])

    return {
        "los"          : index,
        "axis"         : ax_z,
        "z"            : los["z"],
        "n_part"       : m.size,
        "max_b_over_h" : b_over_h.max(),
        "M_gas_Msun"   : m.sum(),
        "M_HI_Msun"    : m_HI.sum(),
        "HI_chimes_eq" : m_HI.sum() / m_HI_eq.sum(),
        "lognH_gas_med": weighted_percentiles(log_nH, m,    (50,))[0],
        "logT_gas_med" : weighted_percentiles(log_T,  m,    (50,))[0],
        "lognH_HI_med" : weighted_percentiles(log_nH, m_HI, (50,))[0],
    }

def check_gas(filename, gas):
    """Print the checks on the gas of a snapshot (box in velocity, Omega_HI, memory)."""
    box_kms  = gas["a"] * gas["Hz"] * gas["L"]                                         # box length in velocity
    Omega_HI = np.sum(gas["m_HI"], dtype=np.float64) / (gas["L"]**3 * gas["rho_crit0"]) # convert to double precision (float64) if masses saved in float32, 4 byte single precision to save mem
    n_part   = gas["mass"].size
    nbytes   = sum(v.nbytes for v in gas.values() if isinstance(v, np.ndarray))

    print(f"\n[+] Gas read from {filename}")
    print(f"     z, a, H(z) [km/s/Mpc]          :     {gas['z']:.3f}, {gas['a']:.4f}, {gas['Hz']:.2f}")
    print(f"     Box [cMpc], in velocity [km/s] :     {gas['L']:.2f}, {box_kms:.1f}")
    print(f"     Gas particles                  :     {n_part}")
    print(f"     Omega_HI                       :     {Omega_HI:.3e}")
    print(f"     Memory of the arrays           :     {nbytes / 1e9:.2f} GB "
          f"({nbytes / n_part:.0f} B/particle -> m5: {nbytes / n_part * 4.24e8 / 1e9:.0f} GB)")

def main():
    args = parse_args()

    if args.list:
        numbers, z, per_axis = los_catalogue()
        print(f"\n[+] {numbers.size} LOS files in {LOS_DIR}")
        for n, zi, c in zip(numbers, z, per_axis):
            print(f"     los_{n:04d}   z = {zi:.3f}   LOS along x/y/z = {c}")
        a = 1.0 / (1.0 + z)
        print(f"     Cadence a_(i+1)/a_i = 1.01, no gaps: {np.allclose(a[1:] / a[:-1], 1.01, rtol=1e-3)}")
        return

    if args.snap is not None:                              # own sightlines from a snapshot
        filename = os.path.join(DEFAULT_SNAP_DIR, args.run, "SOAP-HBT",
                                f"colibre_with_SOAP_membership_{args.snap:04d}.hdf5")
        gas = read_gas(filename)
        check_gas(filename, gas)

        # ---- Multiple sightlines ----
        if args.nlines is not None:
                
            # ---- Function random_sightlines from sightlines.py (random sightlines through the whole box) ----
            rand_sightlines = random_sightlines(gas, args.nlines, args.dv_win, args.seed)
            print(f"\n[+] {args.nlines} random sightlines at z={rand_sightlines['z']:.2f}, dv = +-{args.dv_win} km/s, seed {args.seed}")

            # Absorption path test
            npl    = rand_sightlines["n_per_line"]       # counts of absorber classe (below, LLS, sub-DLA, DLA) for each line
            dX_tot = args.nlines * rand_sightlines["dX"] # absorption path

            # Test 1: dX from the length and from the velocity extent of the box (units)
            box_kms = gas["a"] * gas["Hz"] * gas["L"]
            dX_v    = (1 + gas["z"])**2 * gas["H0"] / gas["Hz"] * (1 + gas["z"]) * box_kms / C_KMS
            print(f"     dX per line (length, velocity)    :     {rand_sightlines['dX']:.6f}, {dX_v:.6f}")

            # Test 2: per-line counts agree with the list of all absorbers
            # np.array_equal is true if two arrays have the same shape and elements, sum axis=0 -> over all the rows -> sum of class counts over all the lines
            all_counts = np.bincount(np.digitize(rand_sightlines["logN"], ABS_EDGES), minlength=ABS_NAMES.size)
            print(f"     per-line counts consistent        :     {np.array_equal(npl.sum(axis=0), all_counts)}")

            # Statistics per class of absorbers (total counts, mean, variance, mean transimission)
            for c, name in enumerate(ABS_NAMES[1:], start=1):   # skip "below" with ABS_NAMES[1:] (exluded by the NHI lower treshold in find_absorbers)
                n = npl[:, c].sum()     # total count for each class: [tot LLS, tot sub-DLA, tot DLA] (c runs over each colum) (npl = (n_lines, 4), initially)
                mean = npl[:, c].mean() # mean count for each class: [mean LLS, mean sub-DLA, mean DLA]
                disp = f"{npl[:, c].var(ddof=1) / mean:.2f}" if mean > 0 else "-"   # np.var compute the variance (ddof=1 for sampling variance, dividing by n−1). Poisson -> 1
                print(f"     {name:7s}: total counts n = {n:5d}   dN/dX = {n / dX_tot:.3f} +- {np.sqrt(n) / dX_tot:.3f}"
                      f"   per line = {mean:.3f}   var/mean = {disp}")
            print(f"     <F> = {rand_sightlines['F_mean'].mean():.4f} +- {rand_sightlines['F_mean'].std(ddof=1) / np.sqrt(args.nlines):.4f}")

            # Save
            os.makedirs(args.out, exist_ok=True)
            path = os.path.join(args.out, f"sightlines_snap{args.snap:04d}_n{args.nlines}"
                                          f"_dv{args.dv_win:.0f}_seed{args.seed}.npz")
            # np.savez save several arrays into a single file in uncompressed .npz format
            np.savez(path, run=args.run, snap=args.snap, **rand_sightlines)    # one file, every key -> one array, metadata in the file
            print(f"     [saved] {path}")
            print(f'     --- to read the file: r = np.load(path) e r["logN"] ---')
            return

        # ---- Single sightline ----

        # ---- Function select_particles from sightlines.py (gas particles whose kernel (H = gamma h) intersects the sightline) ----
        idx, b = select_particles(gas, args.axis, *args.xy)
        H_sel  = gas["H"][idx]
        print(f"\n[+] Sightline along axis {args.axis} at {args.xy} cMpc")
        print(f"     Particles intersecting it                            :     {idx.size} ({idx.size / gas['mass'].size:.2e} of all)")
        print(f"     Kernel radius (H) range of these particles [cMpc]    :     [{H_sel.min():.3e} - {H_sel.max():.3e}]")

        # ---- Function deposit from sightlines.py (deposit HI of the selected particles along the sightline) ----
        print(f"\n[--] Column deposition onto pixels")
        line = deposit(gas, idx, b, args.axis, column_tables()) # column_tables lookup table built in sph_kernel.py
        print(f"     Pixels (1 km/s)                      :     {line['N_HI'].size}")
        print(f"     Conservation sum(pixels)/sum(parts)-1:     {line['col_sum'] / line['col_total'] - 1:.1e}")
        print(f"     log10 max N_HI [cm^-2]               :     {np.log10(line['N_HI'].max()):.2f}")
        
        # ---- Function optical_depth from sightlines.py (Lyman-alpha optical depth tau per pixel of a sightline) ----
        print(f"\n[--] Optical depth and mean trasmitted flux")
        tau = optical_depth(line, damping=True)
        dv_cms = (line["v_H"][1] - line["v_H"][0]) * 1e5                     # pixel width in velocity, converted in cm/s
        area   = tau.sum() * dv_cms / (SIGMA_LYA * line["N_HI"].sum()) - 1   # int tau dv = sigma sum N
        print(f"     tau area check (int tau dv / sigma N - 1):     {area:.1e}")
        print(f"     tau max, mean transmitted flux <F>       :     {tau.max():.2e}, {np.exp(-tau).mean():.4f}")

        # ---- Function find_absorbers from sightlines.py: Absorbers classification. Stability test against different deltav windows -----
        print(f"\n[--] Absorbers in redshift space, stability vs the window +-dv")
        for dv_win in (2, 5, 10, 25, 50, 100, 200): # stability of the absorbers vs window
            v_abs, logN = find_absorbers(line, dv_win)
            print(f"     dv = +-{dv_win:3d} km/s: v = {np.round(v_abs)}, logN = {np.round(logN, 2)}, "
                    f"class = {absorber_class(logN)}")
            
        return

    filename = os.path.join(LOS_DIR, f"los_{args.file:04d}.hdf5")
    rows     = [summarise_sightline(filename, i) for i in args.los]
    columns  = list(rows[0].keys())

    print(f"\n[+] Sightline summary of {filename} ({len(rows)} sightlines)")
    print("     " + " ".join(f"{c:>13}" for c in columns))
    for row in rows:
        print("     " + " ".join(f"{row[c]:13.4g}" for c in columns))

    if args.save is not None:
        table = np.array([[row[c] for c in columns] for row in rows])
        np.savetxt(args.save, table, header=" ".join(columns), fmt="%.6e")
        print(f"\n     [saved] {args.save}")
    
if __name__ == "__main__":
    main()
