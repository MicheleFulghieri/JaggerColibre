"""Build sightlines through the gas of a snapshot (internal comoving units: 
   cMpc, km/s, 1e10 Msun)."""

import numpy as np

from astropy import constants as const, units as au
from scipy.interpolate import RegularGridInterpolator
from scipy.special import voigt_profile

from sph_kernel import BETA_MAX, column_tables

MSUN10_G = 1e10 * const.M_sun.cgs.value     # internal mass unit (1e10 Msun) in g
M_H_G    = const.m_p.cgs.value              # g, mass of an H atom (proton mass, to 0.05%)
MPC_CM   = (1.0 * au.Mpc).to(au.cm).value   # 1 Mpc in cm
C_KMS = const.c.to("km/s").value            # speed of light, km/s

# --- Lyman-alpha atomic data (Morton 2003, ApJS 149, 205) ---
LYA_LAMBDA_CM = 1215.67e-8                  # rest wavelength, cm
LYA_F         = 0.4164                      # oscillator strength
LYA_GAMMA     = 6.265e8                     # damping constant (spontaneous decay rate), s^-1
K_B           = const.k_B.cgs.value         # erg/K

# Integrated cross section sigma = (pi e^2 / m_e c) f lambda [cm^3/s] (= 0.02654 * f * lambda); e in esu (CGS-Gaussian)
SIGMA_LYA = np.pi * const.e.gauss.value**2 / (const.m_e.cgs.value * const.c.cgs.value) * LYA_F * LYA_LAMBDA_CM
# Lorentzian half width at half maximum, in velocity: Gamma lambda / (4 pi)   [cm/s]
GAMMA_LYA_V = LYA_GAMMA * LYA_LAMBDA_CM / (4.0 * np.pi)

# --- HI absorber classes, log10 N_HI [cm^-2] (LLS: tau_LL = 1; sub-DLA: Peroux+2003; DLA: Wolfe+1986) ---
ABS_EDGES = np.array([17.2, 19.0, 20.3])
ABS_NAMES = np.array(["below", "LLS", "subDLA", "DLA"])

# --- Sightlines parameters ----
DV_WIN = 25.0  # km/s, half-width of the velocity window of the absorbers

def select_particles(gas, axis, x0, y0):
    """Gas particles whose kernel (radius H = gamma h) intersects the line parallel to `axis` (0 = x, 1 = y, 2 = z)
       through (x0, y0) [cMpc] on the two perpendicular axes.
       Returns the particle indices and their impact parameters b [cMpc] (periodic box)."""
    #   axis = "z": the line runs along z, (x0, y0) are its (x, y)
    #   axis = "x": the line runs along x, (x0, y0) are its (y, z)
    #   axis = "y": the line runs along y, (x0, y0) are its (x, z)
    t1, t2 = [i for i in range(3) if i != axis]
    L  = gas["L"]
    dx = gas["pos"][:, t1] - x0          # component of the distance in the plane
    dy = gas["pos"][:, t2] - y0
    dx -= L * np.round(dx / L)           # minimum image
    dy -= L * np.round(dy / L)
    b   = np.hypot(dx, dy)               # impact parameter
    # (N_sel,) 1D array of integers of the index of the particles interesecting the Los in the snapshot, so that deposit consider only these
    idx = np.flatnonzero(b < gas["H"])   # b < gas["H"] creates a Npart vector, N_sel True values where the SPH sphere intersects the sightline
    return idx, b[idx]

def deposit(gas, idx, b, axis, tables, pixel_kms=1.0):
    """Deposit the HI of the selected particles on the pixels of a sightline (real space, Hubble velocity).
       gas, idx, b : output of read_gas and select_particles (cMpc, km/s, 1e10 Msun)
       axis        : direction of the line (0, 1, 2)
       tables      : output of column_tables (beta, Sigma(beta), u, P(beta, u))
       Returns per pixel: v_H [km/s] (pixel centre), N_HI [cm^-2, physical], v_HI [km/s], T_HI [K],
       plus col_total (sum of the particle columns, for the conservation check)."""
    # Impact parameter, kernel_column, line coordinate, fraction of the column at coordinate < u 
    beta_g, sigma_g, u_g, P_g = tables # unpack from lookup table column_tables in sph_kernel.py
    P_linear = RegularGridInterpolator((beta_g, u_g), P_g, method='linear')  # built once per call

    # --- Pixels: box length in velocity (Hubble flow) split into pixels of ~pixel_kms ---
    L = gas["L"]                              # box side, cMpc
    box_kms = gas["a"] * gas["Hz"] * L        # Hubble delta_vel corresponding to physical box side
    npix = int(round(box_kms / pixel_kms))    # round to closest integer
    dl = L / npix                             # pixel size, cMpc

    # --- Selected particles, indexing via idx ---
    H = gas["H"][idx]                         # kernel radius, cMpc
    beta = np.minimum(b / H, BETA_MAX)        # preventing to exceed the table
    l = gas["pos"][idx, axis]                 # position along the line, cMpc
    c = H * np.sqrt(1.0 - beta**2)            # half chord of the line inside the kernel
    weight = gas["m_HI"][idx] * np.interp(beta, beta_g, sigma_g) / H**2   # total column, 1e10 Msun / cMpc^2

    # --- Pixel edges touched by each particle (unwrapped integers: may be < 0 or > npix), (N_sel,) 1D array of integers ---
    k_lo    = np.floor((l - c) / dl).astype(np.int64) # leftmost pixel edge index before chord entry
    k_hi    = np.ceil((l + c) / dl).astype(np.int64)  # rightmost pixel edge index after chord exit
    n_edges = k_hi - k_lo + 1 # number of the edges enclosing the spehere (npix + 1)

    # --- Split the particle into as many elements as there are edges: one element per (particle, edge) ---
    # repeats the index of each particle as many times as there are walls associated with it
    owner = np.repeat(np.arange(idx.size), n_edges)               # particle of each element (particle owning the edge)
    start = np.repeat(np.cumsum(n_edges) - n_edges, n_edges)      # starting offset of each particle block in flattened array

    k = k_lo[owner] + (np.arange(owner.size) - start)             # unwrapped edge index k for every (particle, edge) element

    # --- Cumulative fraction P at every edge (0 before the chord, 1 after it) ---
    u_e = np.clip((k * dl - l[owner]) / c[owner], -1.0, 1.0) # normalized chord coordinate u = (e_k - l)/c in [-1, 1], clip for P = 0 or 1 out of the support
    P_e = P_linear(np.column_stack([beta[owner], u_e]))      # cumulative mass fraction before edge k: P(-1)=0, P(1)=1

    # --- Pixel contributions: differences between consecutive edges of the SAME particle ---
    same  = owner[1:] == owner[:-1]                           # boolean mask to discard the difference between the last edge of a particle and the first of the next
    p_own = owner[:-1][same]                                  # local particle index for each valid pixel segment
    pix = k[:-1][same] % npix                                 # wrap pixel index into [0, npix) for periodic box
    w  = weight[p_own] * np.diff(P_e)[same]                   # HI column deposited in pixel `pix`: weight * (P_{k+1} - P_k)                

    # --- Accumulate on the pixels (minilength=npix to have npix elements even if last pixels are empty) ---
    col  = np.bincount(pix, weights=w, minlength=npix) # bincount sums the weights of equal indices
    colv = np.bincount(pix, weights=w * gas["vel"][idx, axis][p_own], minlength=npix)
    colT = np.bincount(pix, weights=w * gas["T"][idx][p_own], minlength=npix)

    # --- Convert to physical N_HI and compute HI-weighted averages (0 in empty pixels to avoid 0/0) ---
    filled = col > 0
    return {
        "v_H"      : (np.arange(npix) + 0.5) * box_kms / npix,                    # pixel center in Hubble velocity [km/s]
        "N_HI"     : col * MSUN10_G / M_H_G / (gas["a"] * MPC_CM)**2,             # physical HI column density [cm^-2]
        "v_HI"     : np.divide(colv, col, out=np.zeros(npix), where=filled),      # HI-weighted peculiar velocity [km/s]
        "T_HI"     : np.divide(colT, col, out=np.zeros(npix), where=filled),      # HI-weighted temperature [K]
        "col_total": weight.sum(),                                                # analytical sum of particle columns (conservation check)
        "col_sum"  : col.sum(),                                                   # deposited sum across all pixels (must match col_total)
    }

def optical_depth(line, damping=True):
    """Lyman-alpha optical depth tau per pixel of a sightline (output of deposit).
       Each pixel k is an absorber of column N_HI[k] at velocity v_H[k] + v_HI[k] (redshift space),
       with a Voigt profile: thermal Gaussian (b = sqrt(2 k T / m_H)) convolved with the natural
       Lorentzian (damping wings). damping=False gives a pure Gaussian."""
    v_H = line["v_H"]              # pixel center in Hubble velocity [km/s] (from deposit)
    npix = v_H.size
    dv_pix  = v_H[1] - v_H[0]      # pixel width, km/s
    box_kms = dv_pix * npix        # periodicity of the line in velocity [km/s]

    # initialization
    tau = np.zeros(npix) # pre-allocation
    gamma = GAMMA_LYA_V if damping else 0.0

    for k in np.flatnonzero(line["N_HI"] > 0):  # empty pixels don't contribute to absorption
        dv = v_H - (v_H[k] + line["v_HI"][k])              # distance from the line centre, km/s
        dv -= box_kms * np.round(dv / box_kms)             # minimium image in velocity
        b_cms = np.sqrt(2 * K_B * line["T_HI"][k] / M_H_G) # thermal Doppler broadening, cm/s
        # voigt_profile is normalised to 1 over its argument: with dv in cm/s it is in s/cm,
        # so N [cm^-2] * sigma [cm^3/s] * phi [s/cm] is dimensionless
        tau += line["N_HI"][k] * SIGMA_LYA * voigt_profile(dv * 1e5, b_cms / np.sqrt(2), gamma) # dv * 1e5, km/s -> cm/s, np.sqrt(2) from scipy convention on b

    return tau

def find_absorbers(line, dv_win=DV_WIN, logN_min=ABS_EDGES[0]):
    """Absorbers along a sightline (output of deposit): total N_HI within +-dv_win [km/s] in redshift space.
       Greedy: take the window with the largest column, record it, blank it, repeat while above 10**logN_min.
       Returns the column-weighted centre velocity [km/s] and log10 N_HI [cm^-2] of each absorber."""
    # Sightline velocity pixel and peculiar velocity of HI absorbers (using line from deposit function)
    v_H = line["v_H"]              # pixel center in Hubble velocity [km/s] (from deposit), (npix) 1D array
    v_HI = line["v_HI"]            # HI-weighted peculiar velocity [km/s] (from deposit)
    npix = v_H.size
    dv_pix  = v_H[1] - v_H[0]      # pixel width, km/s
    box_kms = dv_pix * npix        # periodicity of the line in velocity [km/s]

    # Column in redshift space: each pixel moved by its HI-weighted peculiar velocity (periodic), as seen by an observer
    pix = np.floor((v_H + v_HI) / dv_pix).astype(np.int64) % npix # mapping pixel in redshiift space: floor() -> pixel at which it falls, % for periodicity, int64 for bincoint indices
    N_z = np.bincount(pix, weights=line["N_HI"], minlength=npix)  # use the HI column (tau is saturated for LLS, sub-DLA and DLA)

    # Periodic sum over 2m+1 pixels: how much of a column lies within +- deltav of each pixel
    m = max(1, int(round(dv_win / dv_pix)))  # half window in pixel units (DV_WIN is half amplitude of the velocity window), max with 1 for the limit case m=0 if DV_WIN < dv_pix/2
    off = np.arange(-m, m + 1)               # pixel offsets inside a window
    v_abs, logN = [], []

    while True:
        # periodic moving sum over 2m+1 pixels: pad with the wrapped ends and convolution with a vector of ones gives the sum of the neighbours
        N_px_abs = np.concatenate((N_z[-m:], N_z, N_z[:m])) # paddinig: total column in a pixel window centered in the pixel k and large 2m + 1, (npix + 2m) array
        N_win = np.convolve(N_px_abs, np.ones(2 * m + 1), mode='valid') # 'valid' gives the value only where the two arrays fully overlaps -> npix values

        # Find the pixel of the stronger absorber (the class is established based on the sum, not on N_z, the peak)
        k = N_win.argmax() # index of the center of the (2 deltav + 1) km/s (e.g. 51 km/s for deltav = 25 km/s) window which contains the maximum total column of HI along the entire sightline

        # Exit condition: if even the richest window is below the LLS, it doesn't rest no absorber
        if N_win[k] < 10**logN_min:
            break

        win = (k + off) % npix # window in periodic indices

        # Store the position and the column
        # If the column as a plateau argmax finds only the first value of N_win, while the actual center (% box_kms safe across the periodic edge)
        v_abs.append((v_H[k] + dv_pix * np.sum(N_z[win] * off) / N_win[k]) % box_kms) # column-weighted centroid as an offset from pixel k: p.sum(N_z[win] * off) / N_win[k] is the mean displacement in px wrt k
        logN.append(np.log10(N_win[k]))
        N_z[win] = 0.0                  # blank the window just cataloged: the next iteration finds the next stronger system of the sightline
    return np.array(v_abs), np.array(logN)

def absorber_class(logN):
    """Class name of each absorber from its log10 N_HI [cm^-2] (edges ABS_EDGES, left edge included). 
    - "below"  :  logN < 17.2
    - "LLS"    :  17.2 <= logN < 19.0
    - "subDLA" :  19.0 <= logN < 20.3
    - "DLA"    :  logN >= 20.3 """
    return ABS_NAMES[np.digitize(logN, ABS_EDGES)] # np.digitize returns the index of the interval of ABS_EDGES on which logN falls

def random_sightlines(gas, n_lines, dv_win=DV_WIN, seed=42):
    """Random sightlines through the whole box: positions uniform in the plane, axes cycled 0, 1, 2, 0, ...
       For each line: deposit -> tau -> mean flux <F>, absorbers within +-dv_win [km/s], counts per class.
       Returns a dict with
         per absorber : logN [log10 cm^-2], v_abs [km/s], line_id (index of its line)
         per line     : F_mean, n_per_line (n_lines, 4) counts below/LLS/subDLA/DLA, axes, xy [cMpc]
         scalars      : dX = H0 (1+z)^2 L / c (absorption path of ONE line), z, dv_win, seed"""
    rng = np.random.default_rng(seed)   # reproducibility: same seed -> same lines
    
    axes = np.arange(n_lines) % 3  # 0, 1, 2, 0, ...: balance the number of lines beetween the axes, no preferred direction
    xy = rng.uniform(0.0, gas["L"], size=(n_lines, 2))   # row i = (x0, y0) of line i, uniform in [0, L), L non included (periodicity: L=0)
    tables = column_tables()       # instantiate the table from sph_kernel.py, independent of the line: build once

    # containers for line data, for each line (length=n_lines): known length -> preallocated arrays
    F_mean = np.zeros(n_lines)
    class_counts = np.zeros((n_lines, ABS_NAMES.size), dtype=np.int64)  # for each line counts the four classes (below/LLS/subDLA/DLA)

    # lists for absorbers: unknown length -> lists, joined at the end
    # line_id = [ [ 0, 0, ...], [1, 1, ...], ..., [n, n, ...]] number of the line repeated for the number of the absorbers, for each line
    logN, v_abs, line_id = [], [], []

    for i in range(n_lines):
        # Select the particles intersecting the los, deposit the column
        part_idx, part_b = select_particles(gas, axes[i], xy[i, 0], xy[i, 1]) # index and impact parameter of particles whose kernel intersects the los
        line = deposit(gas, part_idx, part_b, axis=axes[i], tables=tables, pixel_kms=1.0) # dictionary of v_H, N_HI, v_HI, T_HI per pixel of the line

        # Optical depth and trasmission
        tau = optical_depth(line, damping=True) # optical depth per pixel
        F_mean[i] = np.exp(-tau).mean()         # mean of the flux

        # Velocity and column of the absorber 
        vel, lN = find_absorbers(line, dv_win=dv_win, logN_min=ABS_EDGES[0])

        # Counts of the absorbers per line (class "below" zero counts due to lower treshold logN_min in find_absorbers)
        # np.digitize count the lN in each ABS_EDGES bin and bincount counts the occurrencies of each index and due to ABS_NAMES.size returns always 4 numbers
        class_counts[i] = np.bincount(np.digitize(lN, ABS_EDGES), minlength=ABS_NAMES.size)

        # Fill the containsers
        logN.append(lN)
        v_abs.append(vel)
        line_id.append(np.full(lN.size, i)) # for each line [ i, i, i, ...], number of the line repeated for the number of the absorbers. If lN is empty, np.full(0, i) is just an empty array

    return {
        # concatenate joins a list of arrays even empty or with different lengths into a single array
        # np.array() of lists with different dimensions would raise a ValueError
        "logN"      : np.concatenate(logN),     # 1D array with the columns of the absorbers
        "v_abs"     : np.concatenate(v_abs),    # 1D array with the velocities of the absorbers
        "line_id"   : np.concatenate(line_id),  # line to which each absorber belongs
        "F_mean"    : F_mean,                   # mean flux along each line
        "n_per_line": class_counts,             # count of classes for each line
        "axes"      : axes,                     # ax to which the sightline is parallel to (0, 1 or 2)
        "xy"        : xy,                       # coordinates of the sightline in the plane transverse to the box
        "dX"        : gas["H0"] * (1 + gas["z"])**2 * gas["L"] / C_KMS,   # absorption path of one line
        "z"         : gas["z"],  # redshift of the box in which the sightline is taken
        "dv_win"    : dv_win,    # half-width of the velocity window of the absorbers
        "seed"      : seed,      # reproducibility
    }
