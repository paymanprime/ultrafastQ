"""Harmonics of H2+ (R = 2 bohr) aligned along the field, and of a one-centre reference
with the same ionization potential (hydrogenic Z = sqrt(2 x 1.1026342) = 1.48499), on the same grid and pulse.

    python docs/h2plus_hhg.py molecule   # ~2.5 minutes
    python docs/h2plus_hhg.py atom       # ~1 minute
    python docs/h2plus_hhg.py combine    # writes src/ultrafastq/benchmarks/data/h2plus/h2plus_r2_hhg.npz
    python docs/h2plus_hhg.py molecule_2p6e14   # the same at 2.6e14 W/cm^2 (~2.5 minutes)
    python docs/h2plus_hhg.py gated     # constant-amplitude sine, 1.25 cycles, both systems (~1.5 minutes)
    python docs/h2plus_hhg.py two_colour   # w + 0.01 (2w), five cycles (unresolved harmonics: not used for C5.4)
    python docs/h2plus_hhg.py gated_2w_x   # one gated half-cycle with 0.01 sin(2wt) (~1 minute)
    python docs/h2plus_hhg.py gated_2w_y   # the same with 0.01 cos(2wt) (~1 minute)
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.tdse3d.molecular import H2PLUS_R2, molecular_tdse_run  # noqa: E402
from ultrafastq.tdse3d.potentials import Coulomb  # noqa: E402
from ultrafastq.tdse3d.pulses import LibraryPulse  # noqa: E402
from ultrafastq.tdse3d.solver import TDSE3D  # noqa: E402

LAM_NM, I_WCM2, N_CYC = 780.0, 2e14, 5
omega = 45.5634 / LAM_NM
E0 = np.sqrt(I_WCM2 / 3.50944758e16)
pulse = LibraryPulse(E0, omega, N_CYC)
grid_kw = dict(l_max=50, dr=0.05, r_abs=45.0, width=25.0)
DATA = HERE.parent / "src" / "ultrafastq" / "benchmarks" / "data" / "h2plus"
part = sys.argv[1] if len(sys.argv) > 1 else "combine"
if part == "molecule":
    t0 = time.time()
    mol = molecular_tdse_run([(1.0, 1.0), (-1.0, 1.0)], pulse, dt=0.025, pts_per_cycle=200, **grid_kw)
    np.savez_compressed(DATA / "_part_molecule.npz", t=mol["t"], dipole=mol["dipole"], norm=mol["norm"], energy=mol["energy"],
                        seconds=time.time() - t0)
    print(f"molecule: {time.time() - t0:.0f} s, E0 = {mol['energy']:.5f}, final norm {mol['norm'][-1]:.5f}")
elif part == "molecule_2p6e14":                                     # the structural test: a 30 % higher intensity
    t0 = time.time()
    p2 = LibraryPulse(np.sqrt(2.6e14 / 3.50944758e16), omega, N_CYC)
    mol = molecular_tdse_run([(1.0, 1.0), (-1.0, 1.0)], p2, dt=0.025, pts_per_cycle=200, **grid_kw)
    np.savez_compressed(DATA / "h2plus_r2_hhg_2p6e14.npz", t=mol["t"], dipole_molecule=mol["dipole"], norm_molecule=mol["norm"],
                        energy_molecule=mol["energy"], omega=omega, E0=float(p2.E0), intensity_wcm2=2.6e14, n_cycles=N_CYC, R=2.0, dt=0.025,
                        **grid_kw, seconds_molecule=time.time() - t0)
    print(f"molecule at 2.6e14: {time.time() - t0:.0f} s, final norm {mol['norm'][-1]:.5f}")
elif part == "gated":                                               # single short trajectory (van der Zwan and Lein 2010)
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class SinePulse:                                                # E(t) = E0 sin(omega t), constant amplitude, E(0) = 0
        E0: float
        omega: float
        n_cycles: float

        def field(self, t):
            t = np.asarray(t, float)
            return np.where((t >= 0) & (t <= 2 * np.pi * self.n_cycles / self.omega), self.E0 * np.sin(self.omega * t), 0.0)

        def vector_potential(self, t):
            t = np.clip(np.asarray(t, float), 0.0, 2 * np.pi * self.n_cycles / self.omega)
            return self.E0 / self.omega * (np.cos(self.omega * t) - 1.0)
    t0 = time.time()
    sp = SinePulse(E0, omega, 1.25)
    mol = molecular_tdse_run([(1.0, 1.0), (-1.0, 1.0)], sp, dt=0.025, pts_per_cycle=400, **grid_kw)
    Z = np.sqrt(-2 * H2PLUS_R2["1s_sigma_g"])
    atom = TDSE3D(Coulomb(Z), **grid_kw).run(sp, dt=0.025, pts_per_cycle=400)
    np.savez_compressed(DATA / "h2plus_r2_gated.npz", t=mol["t"], dipole_molecule=mol["dipole"], dipole_atom=atom["dipole"],
                        energy_molecule=mol["energy"], Z_atom=Z, omega=omega, E0=E0, intensity_wcm2=I_WCM2, n_cycles=1.25, R=2.0,
                        dt=0.025, **grid_kw, seconds=time.time() - t0)
    print(f"gated runs: {time.time() - t0:.0f} s")
elif part == "two_colour":                                          # A weak coherent 2w field breaks the inversion symmetry
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class TwoColourPulse:                                           # E0 sin^2(pi t/tau) [cos(w t) + eps cos(2 w t)]
        E0: float
        omega: float
        n_cycles: float
        eps: float

        def field(self, t):
            t = np.asarray(t, float)
            tau = 2 * np.pi * self.n_cycles / self.omega
            env = np.where((t >= 0) & (t <= tau), np.sin(np.pi * t / tau) ** 2, 0.0)
            return self.E0 * env * (np.cos(self.omega * t) + self.eps * np.cos(2 * self.omega * t))
    t0 = time.time()
    tp = TwoColourPulse(E0, omega, N_CYC, 0.01)
    mol = molecular_tdse_run([(1.0, 1.0), (-1.0, 1.0)], tp, dt=0.025, pts_per_cycle=200, **grid_kw)
    np.savez_compressed(DATA / "h2plus_r2_two_colour.npz", t=mol["t"], dipole_molecule=mol["dipole"], norm_molecule=mol["norm"],
                        energy_molecule=mol["energy"], omega=omega, E0=E0, eps_2w=0.01, intensity_wcm2=I_WCM2, n_cycles=N_CYC, R=2.0, dt=0.025,
                        **grid_kw, seconds_molecule=time.time() - t0)
    print(f"two-colour run: {time.time() - t0:.0f} s, final norm {mol['norm'][-1]:.5f}")
elif part in ("gated_2w_x", "gated_2w_y"):                         # One gated half-cycle with a weak 2w field in quadrature x or y
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class SineTwoColour:                                            # E0 [sin(w t) + eps sin(2 w t + phi)], constant amplitude
        E0: float
        omega: float
        n_cycles: float
        eps: float
        phi: float

        def field(self, t):
            t = np.asarray(t, float)
            inside = (t >= 0) & (t <= 2 * np.pi * self.n_cycles / self.omega)
            return np.where(inside, self.E0 * (np.sin(self.omega * t) + self.eps * np.sin(2 * self.omega * t + self.phi)), 0.0)
    t0 = time.time()
    phi = 0.0 if part.endswith("x") else np.pi / 2
    sp = SineTwoColour(E0, omega, 1.25, 0.01, phi)
    mol = molecular_tdse_run([(1.0, 1.0), (-1.0, 1.0)], sp, dt=0.025, pts_per_cycle=400, **grid_kw)
    np.savez_compressed(DATA / f"h2plus_r2_{part}.npz", t=mol["t"], dipole_molecule=mol["dipole"], energy_molecule=mol["energy"],
                        omega=omega, E0=E0, eps_2w=0.01, phi_2w=phi, intensity_wcm2=I_WCM2, n_cycles=1.25, R=2.0, dt=0.025, **grid_kw,
                        seconds=time.time() - t0)
    print(f"{part}: {time.time() - t0:.0f} s")
elif part == "atom":
    t0 = time.time()
    Z = np.sqrt(-2 * H2PLUS_R2["1s_sigma_g"])
    atom = TDSE3D(Coulomb(Z), **grid_kw).run(pulse, dt=0.025, pts_per_cycle=200)
    np.savez_compressed(DATA / "_part_atom.npz", t=atom["t"], dipole=atom["dipole"], acceleration=atom["acceleration"], norm=atom["norm"],
                        Z=Z, seconds=time.time() - t0)
    print(f"atom: {time.time() - t0:.0f} s, final norm {atom['norm'][-1]:.5f}")
else:
    m, a = np.load(DATA / "_part_molecule.npz"), np.load(DATA / "_part_atom.npz")
    out = DATA / "h2plus_r2_hhg.npz"
    np.savez_compressed(out, t=m["t"], dipole_molecule=m["dipole"], norm_molecule=m["norm"], dipole_atom=a["dipole"],
                        acceleration_atom=a["acceleration"], norm_atom=a["norm"], energy_molecule=m["energy"], Z_atom=a["Z"],
                        omega=omega, E0=E0, n_cycles=N_CYC, wavelength_nm=LAM_NM, intensity_wcm2=I_WCM2, R=2.0, dt=0.025, **grid_kw,
                        seconds_molecule=m["seconds"], seconds_atom=a["seconds"])
    (DATA / "_part_molecule.npz").unlink()
    (DATA / "_part_atom.npz").unlink()
    print(f"wrote {out}")
