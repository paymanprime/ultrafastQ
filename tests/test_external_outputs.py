"""The stored-output readers of RMT, tRecX, eTraj.jl and Luna.jl, their conversions to the library's conventions and the
registration of run directories as stored references.

The synthetic files are written here, in each format as the sources cited in the module docstring of
``benchmarks.independent.external_outputs`` describe it, independently of the module's own writers (``format_checks``).
Tolerances are stated before the computation: values read back bit for bit; conversions against closed forms or a
second route at round-off (1e-12 relative or tighter unless stated)."""
import json
import math

import numpy as np
import pytest

from ultrafastq.benchmarks import independent_codes as I
from ultrafastq.benchmarks.independent import external_outputs as X

W0 = 0.057


def _cols(path, header, cols, fmt="{: .16E}"):
    lines = [header] if header else []
    lines += [" ".join(fmt.format(float(v)) for v in row) for row in np.column_stack(cols)]
    path.write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------------------- shared
def test_harmonic_amplitude_is_the_library_measure():
    from ultrafastq.numerics.spectra import spectrum_from_acceleration
    t = 0.25 * np.arange(3201)
    a = np.cos(3 * W0 * t) * np.exp(-(((t - 400.0) / 150.0) ** 2))
    ref = spectrum_from_acceleration(t, a, W0)
    got = X.harmonic_amplitude(t, a, W0)
    assert np.array_equal(got["amplitude"], ref["amplitude"]) and np.array_equal(got["harmonics"], ref["harmonics"])
    # the length form is the SFA's spectral route, -Omega^2 rfft(d hanning) dt (np.hanning and sin^2 differ by
    # round-off, which -Omega^2 amplifies at high frequencies: compared at the level of the transform)
    d = np.sin(W0 * t) * np.exp(-(((t - 400.0) / 150.0) ** 2))
    om = (np.fft.rfftfreq(t.size, 0.25) * 2 * np.pi)[1:]
    sfa = np.fft.rfft(d * np.hanning(t.size))[1:]
    got = X.harmonic_amplitude(t, d, W0, form="length")["amplitude"] / (-(om**2) * 0.25)
    assert np.max(np.abs(got - sfa)) < 1e-14 * np.max(np.abs(sfa))
    with pytest.raises(ValueError):
        X.harmonic_amplitude(np.r_[0.0, 1.0, 3.0], np.zeros(3))
    coarse = np.round(t, 1)                                    # times written with too few digits: the step given
    assert np.array_equal(X.harmonic_amplitude(coarse, a, W0, dt=0.25)["amplitude"], ref["amplitude"])
    with pytest.raises(ValueError):
        X.harmonic_amplitude(t, d, form="dipole")


# ------------------------------------------------------------------------------------------------------------ RMT
def _rmt_run(d, header_field=False):
    """Two solutions on 2001 steps of 0.05 a.u.: EField (3N + 1 columns, no header), expec files with headings and
    Fortran's number forms (D exponents, three-digit exponents without the letter), pop_all with headings, pop_inn
    without, and input.conf."""
    n, dt = 2001, 0.05
    t = dt * np.arange(n)
    env = np.sin(np.pi * t / t[-1]) ** 2
    E = {s: 0.04 * s * env * np.cos(W0 * t) for s in (1, 2)}
    dz = {s: (0.5 * s) * np.cos(W0 * t + 0.3) + 0.01 * np.sin(3 * W0 * t) for s in (1, 2)}
    vz = {s: -(0.5 * s) * W0 * np.sin(W0 * t + 0.3) + 0.03 * W0 * np.cos(3 * W0 * t) for s in (1, 2)}
    dx = {s: 3.0e-104 * s * np.cos(W0 * t) for s in (1, 2)}
    zero = np.zeros(n)
    (d / "input.conf").write_text("&InputData\n# a synthetic run\n Version_Root = 'Ar_'  ! the root\n"
                                  " Intensity = 2.5, 0.5\n Frequency = 0.057D0\n no_of_field_confs = 2\n"
                                  " dipole_output_desired = .TRUE.\n dipole_dimensions_desired = 3*.false.\n/\n")
    suf = "Ar_00002500"                                    # 'Ar_' + str(int(1000 * 2.5)).zfill(8)
    _cols(d / f"EField.{suf}", "Time 0001_x 0001_y 0001_z 0002_x 0002_y 0002_z" if header_field else None,
          [t, zero, zero, E[1], zero, zero, E[2]])
    heads = "Time 0001_x 0001_y 0001_z 0002_x 0002_y 0002_z"
    lines = [heads]
    for k in range(n):
        vals = [t[k], dx[1][k], 0.0, dz[1][k], dx[2][k], 0.0, dz[2][k]]
        toks = [f"{v: .16E}" for v in vals]
        toks[1] = toks[1].replace("E-104", "-104")             # Fortran: E dropped from a three-digit exponent
        toks[2] = toks[2].replace("E", "D")                    # and a D exponent
        lines.append(" ".join(toks))
    (d / f"expec_z_all.{suf}").write_text("\n".join(lines) + "\n")
    _cols(d / f"expec_v_all.{suf}", heads, [t, zero, zero, vz[1], zero, zero, vz[2]])
    _cols(d / f"pop_all.{suf}", "Time 0001 0002", [t, 1 - 0.01 * env, 1 - 0.02 * env])
    _cols(d / f"pop_inn.{suf}", None, [t, 1 - 0.01 * env, 1 - 0.02 * env])
    (d / "EField.inp").write_text("0.0 0.0 0.0 0.0\n")       # the input field: not an output
    return {"t": t, "E": E, "dz": dz, "vz": vz, "dx": dx, "suffix": suf}


def test_rmt_files_are_read_back_bit_for_bit(tmp_path):
    ref = _rmt_run(tmp_path)
    run = X.read_rmt(tmp_path)
    assert run["suffix"] == ref["suffix"] and run["files"]["EField"] == "EField." + ref["suffix"]
    cfg = run["config"]
    assert cfg["version_root"] == "Ar_" and cfg["intensity"] == [2.5, 0.5] and cfg["frequency"] == 0.057
    assert cfg["dipole_output_desired"] is True and cfg["dipole_dimensions_desired"] == [False] * 3
    assert run["field"]["layout"] == "x, y, z per solution" and run["length"]["layout"] == "headings"
    for s in (1, 2):
        assert np.array_equal(run["field"]["solutions"][s]["z"], ref["E"][s])
        assert np.array_equal(run["length"]["solutions"][s]["z"], ref["dz"][s])
        assert np.array_equal(run["length"]["solutions"][s]["x"], ref["dx"][s])
        assert np.array_equal(run["velocity"]["solutions"][s]["z"], ref["vz"][s])
    assert np.array_equal(run["length"]["t"], ref["t"])
    assert set(run["populations"]["pop_all"]["solutions"]) == {1, 2}
    assert run["populations"]["pop_inn"]["solutions"] == {} and set(run["populations"]["pop_inn"]["columns"]) == {"1", "2"}
    lib = X.rmt_to_library(run, sign=1, solution=2)
    assert lib["omega0"] == 0.057 and np.array_equal(lib["field"], ref["E"][2]) and "pop_all" in lib["populations"]
    assert "pop_inn" not in lib["populations"]                  # unlabelled columns are not assigned to solutions
    (tmp_path / "data").mkdir()                                # channel populations: "Time" and four-digit solutions
    _cols(tmp_path / "data" / "popL0001.Ar_00002500", "Time                  0001                  0002",
          [ref["t"], 1e-3 * ref["t"], 2e-3 * ref["t"]])
    (tmp_path / "data" / "popchn.Ar_00002500").write_bytes(b"\x00" * 64)
    run = X.read_rmt(tmp_path)
    ch = run["data_populations"]["popL0001.Ar_00002500"]
    assert np.array_equal(ch["solutions"][2], 2e-3 * ref["t"]) and run["binary_data"] == ["popchn.Ar_00002500"]


def test_rmt_suffix_and_file_discovery(tmp_path):
    assert X.rmt_suffix({"version_root": "He", "intensity": [0.125, 1.0]}) == "He00000125"
    assert X.rmt_suffix({}) == "00001000"
    _rmt_run(tmp_path, header_field=True)
    (tmp_path / "input.conf").unlink()
    run = X.read_rmt(tmp_path)                                 # one file of each name, EField.inp left out
    assert run["suffix"] is None and run["field"]["layout"] == "headings"
    (tmp_path / "EField.other").write_text("0 0 0 0\n")
    with pytest.raises(ValueError, match="give the suffix"):
        X.read_rmt(tmp_path)
    assert X.read_rmt(tmp_path, suffix="Ar_00002500")["files"]["EField"] == "EField.Ar_00002500"


def test_rmt_spectra_in_the_library_convention(tmp_path):
    """On-bin frequencies without a window: rfft is exact deltas, so the length form is -Omega^2 dt n c/2 at the bin
    and zero elsewhere; with the window, a direct O(n^2) sum is the second route.  The sign flips the dipole and the
    amplitudes, not the spectra."""
    n, dt = 1024, 0.1
    t = dt * np.arange(n)
    m1, m3 = 9, 27
    c1, c3 = 0.7 * np.exp(0.4j), 0.02 * np.exp(-1.0j)
    om1, om3 = 2 * np.pi * m1 / (n * dt), 2 * np.pi * m3 / (n * dt)
    d = np.real(c1 * np.exp(1j * om1 * t) + c3 * np.exp(1j * om3 * t))
    v = np.real(1j * om1 * c1 * np.exp(1j * om1 * t) + 1j * om3 * c3 * np.exp(1j * om3 * t))
    hd = "Time 0001_x 0001_y 0001_z"
    _cols(tmp_path / "expec_z_all.x", hd, [t, 0 * t, 0 * t, d])
    _cols(tmp_path / "expec_v_all.x", hd, [t, 0 * t, 0 * t, v])
    run = X.read_rmt(tmp_path)
    lib = X.rmt_to_library(run, sign=1, omega0=om1, window="none")
    exact = np.zeros(n // 2, complex)                          # positive frequencies: bins 1..n/2, d(Omega) = n c/2
    exact[m1 - 1] = n * c1 / 2
    exact[m3 - 1] = n * c3 / 2
    fac = -(lib["omega"] ** 2) * dt                            # -Omega^2 dt; i Omega v(Omega) = -Omega^2 d(Omega) here
    assert np.max(np.abs(lib["amplitude_length"] / fac - exact)) < 1e-12 * np.max(np.abs(exact))
    assert np.max(np.abs(lib["amplitude_velocity"] / fac - exact)) < 1e-12 * np.max(np.abs(exact))
    assert lib["amplitude_length"][m1 - 1] == pytest.approx(-(om1**2) * dt * n * c1 / 2, rel=1e-12)
    assert np.allclose(lib["harmonics"][[m1 - 1, m3 - 1]], [1.0, 3.0], rtol=1e-14, atol=0)
    hann = X.rmt_to_library(run, sign=1, omega0=om1)
    w = np.sin(np.pi * np.arange(n) / (n - 1)) ** 2
    om = 2 * np.pi * np.arange(1, n // 2 + 1) / (n * dt)
    direct = np.exp(-1j * np.outer(om, t)) @ (d * w)
    assert np.max(np.abs(hann["amplitude_length"] / (-(om**2) * dt) - direct)) < 1e-12 * np.max(np.abs(direct))
    flipped = X.rmt_to_library(run, sign=-1, omega0=om1)
    assert np.array_equal(flipped["dipole"], -hann["dipole"]) and np.array_equal(flipped["spectrum_length"], hann["spectrum_length"])
    with pytest.raises(TypeError):
        X.rmt_to_library(run)                                  # the sign is not a default: the sources do not state it
    with pytest.raises(ValueError):
        X.rmt_to_library(run, sign=0)


def test_rmt_absorption_is_rmt_utilities_formula_with_the_electron_coordinate(tmp_path):
    """sigma = -4 pi alpha omega Im[d+(omega)/E+(omega)] (the library, exp(+i omega t)) equals rmt_utilities'
    4 pi omega Im[fft(d)/fft(E)]/c (numpy, exp(-i omega t)) when d is taken as <Z> (sign +1); both vanish at the ends."""
    n, dt = 4096, 0.05
    t = dt * np.arange(n)
    E = 1e-4 * np.exp(-(((t - 100.0) / 6.0) ** 2)) * np.cos(1.2 * (t - 100.0))
    d = -2e-3 * np.exp(-(((t - 105.0) / 15.0) ** 2)) * np.sin(1.1 * (t - 100.0))
    hd = "Time 0001_x 0001_y 0001_z"
    _cols(tmp_path / "expec_z_all.a", hd, [t, 0 * t, 0 * t, d])
    _cols(tmp_path / "EField.a", None, [t, 0 * t, 0 * t, E])
    run = X.read_rmt(tmp_path)
    m = np.arange(30, 49)                                     # where the pulse has its spectrum (omega 0.9-1.5)
    om = 2 * np.pi * m / (n * dt)
    lib = X.rmt_absorption_cross_section(run, om, sign=1)["sigma"]
    from ultrafastq.tdse3d.continuum import FINE_STRUCTURE
    ratio = np.fft.fft(d)[m] / np.fft.fft(E)[m]
    utilities = 4 * np.pi * om * np.imag(ratio) * FINE_STRUCTURE
    assert np.max(np.abs(lib - utilities)) < 1e-12 * np.max(np.abs(utilities))
    assert np.allclose(X.rmt_absorption_cross_section(run, om, sign=-1)["sigma"], -lib, rtol=1e-14, atol=0)


# ---------------------------------------------------------------------------------------------------------- tRecX
def test_trecx_tables_follow_the_grammar_of_its_tools(tmp_path):
    p = tmp_path / "a"
    _cols(p, "# first comment\n# Time: expectation values = (<Z>) <H0>", [np.arange(5.0), np.arange(5.0) ** 2, -np.ones(5)])
    a = X.read_trecx_table(p)
    assert a["axis_names"] == ["Time"] and a["names"] == {1: "<Z>", 2: "<H0>"} and not a["multi"] and len(a["header"]) == 2
    assert np.array_equal(a["columns"]["<Z>"], np.arange(5.0) ** 2)
    p = tmp_path / "b"                                       # no '=': the names cover every column
    _cols(p, "# Energy spec1 spec2", [np.arange(3.0), np.ones(3), 2 * np.ones(3)])
    b = X.read_trecx_table(p)
    assert b["names"] == {1: "spec1", 2: "spec2"}
    p = tmp_path / "c"                                       # names that do not match: the column numbers
    _cols(p, "# kRn: spectrum = only", [np.arange(3.0), np.ones(3), np.ones(3), np.ones(3)])
    assert X.read_trecx_table(p)["names"] == {1: "0", 2: "1", 3: "2"}
    p = tmp_path / "d"                                       # two axes in blank-line separated blocks, commas
    x, y = np.array([0.0, 0.5, 1.0]), np.array([-1.0, 0.0, 1.0, 2.0])
    Z = np.add.outer(x, 10 * y)
    rows = ["# kX, kY: = sigma"]
    for i in range(x.size):
        rows += [f"{float(x[i])!r}, {float(y[j])!r}, {float(Z[i, j])!r}" for j in range(y.size)] + [""]
    p.write_text("\n".join(rows) + "\n")
    dd = X.read_trecx_table(p)
    assert dd["multi"] and dd["separator"] == "," and dd["axis_names"] == ["kX", "kY"] and dd["names"] == {2: "sigma"}
    gx, gy, gz = X.trecx_grid(dd, "sigma")
    assert np.array_equal(gx, x) and np.array_equal(gy, y) and np.array_equal(gz, Z)
    with pytest.raises(ValueError):
        X.trecx_grid(a, "<Z>")


def test_trecx_run_directory_linp_and_conversions(tmp_path):
    for k in ("0000", "0001", "notes"):
        (tmp_path / "Hydrogen" / k).mkdir(parents=True)
    dirs = X.trecx_run_directories(tmp_path / "Hydrogen.inp")
    assert [p.name for p in dirs] == ["0000", "0001"]
    run = dirs[1]
    (run / "linp").write_text("Laser: lambda(nm) = 800 = lam\nLaser: I(W/cm2) = 2e14\nTimePropagation: end = 4 OptCyc\n")
    (run / "inputCopy").write_text("Laser: lambda(nm)\n 800\n")
    (run / "binary").write_bytes(b"\x00\x01")
    n = 2048
    tc = np.arange(n) * (4.0 / n)                             # 4 optical cycles; on-bin harmonics
    t = tc * (2 * np.pi / W0)
    d = 0.3 * np.cos(W0 * t) + 0.01 * np.cos(5 * W0 * t + 0.2)
    _cols(run / "expec", "# Time(OptCyc): = <Z> <Ovr>", [tc, d, np.ones(n)])
    k = np.linspace(0.0, 3.0, 301)
    f = np.exp(-(((k - 1.0) / 0.3) ** 2))
    _cols(run / "spec_total", "# k: = total", [k, f])
    r = X.read_trecx(run, input_copy="inputCopy")
    assert set(r["tables"]) == {"expec", "spec_total"} and r["input_copy"].startswith("Laser:")
    assert X.trecx_parameter(r["linp"], "I(W/cm2)") == ["2e14"] and r["linp"][0]["short"] == "lam"
    ser = X.trecx_dipole_series(r["tables"]["expec"], time="Time(OptCyc)", dipole="<Z>", sign=1, time_unit="OptCyc",
                                omega0=W0, window="none")
    dt = 4.0 * 2 * np.pi / W0 / n
    assert abs(ser["t"][1] - ser["t"][0] - dt) < 1e-12 * dt
    m1, m5 = 4, 20                                             # 4 cycles: harmonic q on bin 4 q
    big = -(W0**2) * dt * n * 0.3 / 2
    assert abs(ser["amplitude"][m1 - 1] - big) < 1e-12 * abs(big)
    assert abs(ser["amplitude"][m5 - 1] - (-((5 * W0) ** 2) * dt * n * 0.01 * np.exp(0.2j) / 2)) < 1e-12 * abs(big)
    with pytest.raises(ValueError):
        X.trecx_dipole_series(r["tables"]["expec"], time=0, dipole="<Z>", sign=1, time_unit="OptCyc")
    e1 = X.trecx_energy_spectrum(r["tables"]["spec_total"], value="total", axis_kind="momentum", density="dP/dk")
    sel = k > 0
    assert np.allclose(e1["dPdE"][sel], f[sel] / k[sel], rtol=1e-15, atol=0) and np.allclose(e1["energies"], k**2 / 2)
    e2 = X.trecx_energy_spectrum(r["tables"]["spec_total"], value="total", axis_kind="momentum", density="dP/(k^2dk)")
    assert np.allclose(e2["dPdE"], k * f, rtol=1e-15, atol=0)
    # probability is conserved: int dP/dE dE = int dP/dk dk
    assert abs(np.trapezoid(e1["dPdE"][sel] * k[sel], k[sel]) - np.trapezoid(f[sel], k[sel])) < 1e-14


_LASER_HEAD = ["# laser dipole field in 0,1,2 = z,x,y directions, and integrals", "#",
               "# time,|A|, dThetaA/dt, dThetaF/dt, Apot[0], Field[0], Int(Field[0]), Int(dField[0]/dt), Apot[1], Field[1], "
               "Int(Field[1]), Int(dField[1]/dt), Apot[2], Field[2], Int(Field[2]), Int(dField[2]/dt)"]


def test_trecx_laser_field_turns_trecx_sign_into_the_library_field(tmp_path):
    """"""
    t = np.linspace(0.0, 300.0, 1201)
    A = 0.4 * np.sin(W0 * t) * np.sin(np.pi * t / 300.0) ** 2
    dA = np.gradient(A, t)
    z = np.zeros_like(t)
    rows = np.column_stack([t, np.abs(A), z, z, A, dA, A, dA] + [z] * 8)
    (tmp_path / "Laser").write_text("\n".join(_LASER_HEAD + [" ".join(f"{v: .17e}" for v in r) for r in rows]) + "\n")
    r = X.trecx_laser_field(tmp_path / "Laser")
    assert np.array_equal(r["t"], t) and np.array_equal(r["A"], A) and np.array_equal(r["E"], -dA)
    assert r["dA_dt_check"] < 1e-12 and r["component"] == 0
    assert np.array_equal(X.trecx_laser_field(X.read_trecx_table(tmp_path / "Laser"))["E"], -dA)
    _cols(tmp_path / "expec", "# Time(OptCyc): = <Z> <Ovr>", [t, A, np.ones_like(t)])
    with pytest.raises(ValueError):
        X.trecx_laser_field(tmp_path / "expec")
    with pytest.raises(ValueError):
        X.trecx_laser_field(tmp_path / "Laser", component=3)


def test_trecx_laser_field_of_the_cluster_pulse_check_is_the_library_pulse():
    """The operator's pulse check of the independent-code runs (tRecX fd6da40, the library's haCC pulse: 400 nm, 2e14 W/cm^2,
    A = -(E0/w) cos^2(pi s/T) sin(w s), T = 16.5 cycles): the reader's E agrees with the library's E = -dA/dt within
    1e-6 of its peak (the operator: A within 3.8e-7), and the raw column differs by twice the field."""
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "docs/long_runs/2026-11-03_independent_codes/data/raw/trecx_pulse_check_laser.txt"
    if not p.is_file():
        pytest.skip("the extracts of the independent-code runs are not in this checkout")
    r = X.trecx_laser_field(p)
    w, E0 = 45.5633525 / 400.0, math.sqrt(2e14 / 3.50944758e16)
    T = 16.5 * 2 * math.pi / w
    s = r["t"] - T / 2
    inside = np.abs(s) <= T / 2
    env = np.cos(math.pi * s / T) ** 2
    A = -(E0 / w) * env * np.sin(w * s)
    E = (E0 / w) * (-(math.pi / T) * np.sin(2 * math.pi * s / T) * np.sin(w * s) + env * w * np.cos(w * s))
    assert np.max(np.abs(r["A"][inside] - A[inside])) < 1e-6 * np.max(np.abs(A))
    assert np.max(np.abs(r["E"][inside] - E[inside])) < 1e-6 * np.max(np.abs(E))
    assert abs(np.max(np.abs(r["field_column"][inside] - E[inside])) / np.max(np.abs(E)) - 2.0) < 1e-5


# ---------------------------------------------------------------------------------------------------------- eTraj
def _etraj_index(p, pmax, n):
    """round(Int, (p + p_max)/(p_max/N*2)) of TrajectorySimulation.jl (ties to even, as Julia's round)."""
    return np.rint((p + pmax) / (pmax / n * 2)).astype(int)


def _etraj_file(path, axes, spec, jld2=False, extra=None):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w", **({"userblock_size": 512} if jld2 else {})) as f:
        f["info"] = "Trajectory simulation output generated by eTraj @ 1.2.3"
        f["params_text"] = "dimension: %d\ntraj_phase_method: CTMC\n" % len(axes)
        for name, ax in zip(("px", "py", "pz"), axes):
            f[name] = ax
        f.create_dataset("momentum_spec", data=np.ascontiguousarray(spec.T), compression="gzip", shuffle=True)
        f["ion_prob"] = 1e-3
        f["ion_prob_uncollected"] = 2e-5
        f["num_effective_traj"] = np.int64(12345)
        for k, v in (extra or {}).items():
            f[k] = v
    if jld2:
        with open(path, "r+b") as fh:
            fh.write(b"HDF5-based Julia Data Format, version 0.2.0\x00 (Julia 1.11.1 64-bit LE)\x00")


def test_etraj_outputs_are_read_in_julias_index_order(tmp_path):
    pytest.importorskip("h5py")
    rng = np.random.default_rng(11)
    ax = [np.linspace(-1.5, 1.5, 30), np.linspace(-1.0, 1.0, 20)]
    spec = rng.uniform(size=(30, 20))
    _etraj_file(tmp_path / "a.h5", ax, spec)
    r = X.read_etraj(tmp_path / "a.h5")
    assert r["format"] == "hdf5" and r["dimension"] == 2 and r["version"] == "1.2.3" and r["num_effective_traj"] == 12345
    assert np.array_equal(r["momentum_spec"], spec) and r["params"] == {"dimension": 2, "traj_phase_method": "CTMC"}
    ax3 = [np.linspace(-1, 1, 8), np.linspace(-1, 1, 6), np.linspace(-1, 1, 5)]
    spec3 = rng.uniform(size=(8, 6, 5))
    _etraj_file(tmp_path / "b.jld2", ax3, spec3, jld2=True)
    r3 = X.read_etraj(tmp_path / "b.jld2")
    assert r3["format"] == "jld2" and r3["dimension"] == 3 and np.array_equal(r3["momentum_spec"], spec3)
    h5py = pytest.importorskip("h5py")                        # a map stored unreversed does not fit its axes
    with h5py.File(tmp_path / "c.h5", "w") as f:
        f["px"], f["py"], f["momentum_spec"] = ax[0], ax[1], spec
    with pytest.raises(ValueError, match="stored reversed"):
        X.read_etraj(tmp_path / "c.h5")
    (tmp_path / "d.txt").write_text("not hdf5")
    with pytest.raises(ValueError):
        X.read_etraj(tmp_path / "d.txt")


def test_etraj_bins_densities_and_maps(tmp_path):
    """Electrons binned by eTraj.jl's rule: the reader's centres hold every electron within half a bin, the stored
    axis is one bin below the centre at -p_max and on it at +p_max, densities, energy spectra and (E, cos theta) maps
    keep the collected probability."""
    pytest.importorskip("h5py")
    rng = np.random.default_rng(5)
    pmax, n = (1.2, 1.0, 0.8), (16, 12, 10)
    p = rng.normal(0.0, 0.4, size=(5000, 3))
    w = rng.uniform(0.0, 1.0, size=5000)
    idx = [_etraj_index(p[:, a], pmax[a], n[a]) for a in range(3)]
    ok = np.all([(idx[a] >= 1) & (idx[a] <= n[a]) for a in range(3)], axis=0)
    spec = np.zeros(n)
    np.add.at(spec, tuple(idx[a][ok] - 1 for a in range(3)), w[ok])
    axes = [np.linspace(-pmax[a], pmax[a], n[a]) for a in range(3)]
    _etraj_file(tmp_path / "m.h5", axes, spec)
    r = X.read_etraj(tmp_path / "m.h5")
    den = X.etraj_momentum_density(r)
    for a, name in enumerate(("px", "py", "pz")):
        c, width = den["centres"][name], den["widths"][name]
        assert width == pytest.approx(2 * pmax[a] / n[a], rel=1e-15)
        assert np.max(np.abs(p[ok, a] - c[idx[a][ok] - 1])) <= 0.5 * width * (1 + 1e-12)
        assert c[0] - axes[a][0] == pytest.approx(width, rel=1e-12) and abs(c[-1] - axes[a][-1]) < 1e-15
    assert abs(den["density"].sum() * den["bin_volume"] / spec.sum() - 1) < 1e-14
    es = X.etraj_energy_spectrum(r, np.linspace(0.0, 1.5, 31))
    assert abs((es["collected"] + es["outside"]) / spec.sum() - 1) < 1e-14
    mp = X.etraj_to_tsurff_map(r, np.linspace(0.0, 3.0, 61), np.linspace(-1.0, 1.0, 11))
    assert abs(mp["yield"] / spec.sum() - 1) < 1e-14         # every bin lies below 3 a.u. here
    total = np.sum(mp["dPdE_dOmega"] * np.diff(np.linspace(0.0, 3.0, 61))[:, None] * 2 * np.pi * 0.2)
    assert abs(total / spec.sum() - 1) < 1e-13 and np.allclose(mp["dPdE"] * 0.05, mp["dPdE_dOmega"].sum(1) * 0.05 * 2 * np.pi * 0.2)
    one = np.zeros(n)                                        # one bin: p = (c_x, c_y, c_z) of bin (12, 3, 5)
    one[11, 2, 4] = 1.0
    _etraj_file(tmp_path / "one.h5", axes, one)
    r1 = X.read_etraj(tmp_path / "one.h5")
    cx, cy, cz = (X.etraj_momentum_density(r1)["centres"][k][i] for k, i in (("px", 11), ("py", 2), ("pz", 4)))
    E = 0.5 * (cx**2 + cy**2 + cz**2)
    m1 = X.etraj_to_tsurff_map(r1, np.linspace(0.0, 3.0, 61), np.linspace(-1.0, 1.0, 11), field_axis="x")
    i, j = np.argwhere(m1["dPdE_dOmega"] > 0)[0]
    assert np.count_nonzero(m1["dPdE_dOmega"]) == 1 and 0.05 * i <= E < 0.05 * (i + 1)
    assert -1 + 0.2 * j <= cx / math.sqrt(2 * E) < -1 + 0.2 * (j + 1)
    assert m1["dPdE_dOmega"][i, j] == pytest.approx(1.0 / (0.05 * 2 * np.pi * 0.2), rel=1e-12)
    flat = X.read_etraj(tmp_path / "m.h5")
    flat["axes"] = {"px": axes[0], "py": axes[1], "pz": np.array([0.0])}
    flat["momentum_spec"] = spec.sum(axis=2, keepdims=True)
    with pytest.raises(ValueError, match="collects every momentum"):
        X.etraj_energy_spectrum(flat, np.linspace(0, 1, 3))


# ----------------------------------------------------------------------------------------------------------- Luna
def _luna_file(path, Ew, z, t, om, transform, field="field-resolved", extra_grid=None, stats=None):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as f:
        f["Eω"] = Ew
        f["z"] = z
        g = f.create_group("grid")
        g["zmax"], g["referenceλ"], g["t"], g["ω"] = float(z[-1]), 8e-7, t, om
        g["sidx"] = np.ones(om.size, bool)
        for k, v in (extra_grid or {}).items():
            g[k] = v
        s = f.create_group("simulation_type")
        s["field"], s["transform"], s["linop"] = field, transform, "constant"
        st = f.create_group("stats")
        for k, v in (stats or {"z": z}).items():
            st[k] = v
        m = f.create_group("meta")
        m["git_commit"], m["sourcecode"] = "abc1234", "x" * 100
        a = f.create_group("prop_capillary_args")
        a["radius"] = "1.25e-4"


def _real_grid(nt=1024, wmax=8e15):
    dt = np.pi / wmax
    t = (np.arange(nt) - nt / 2) * dt                         # Grid.jl: t = (n - N/2) dt
    om = np.arange(nt // 2 + 1) * (2 * np.pi / (nt * dt))
    return t, om, dt


def test_luna_mode_averaged_pulse_under_dispersion(tmp_path):
    """Luna's linear step -i (beta - beta_1 omega) z with beta_2 only: the field read back is the closed-form chirped
    Gaussian Re[T0/sqrt(T0^2 + i beta_2 z) exp(-t^2/(2 (T0^2 + i beta_2 z))) exp(i omega0 t)] (positive chirp for
    beta_2 > 0); in the library's conventions E^ = conj(E_omega) evolves as exp(+i (beta - beta_1 omega) z), the
    energy is independent of A_eff and equals the spectral integral."""
    from ultrafastq.propagation.driver_rzt import EPS0, C
    t, om, dt = _real_grid()
    w0 = 2 * np.pi * C / 8e-7
    T0, b2 = 6e-15, 3.6e-26
    z = np.array([0.0, 1e-3, 2e-3])

    def field(zz):
        q = T0**2 + 1j * b2 * zz
        return np.real(T0 / np.sqrt(q) * np.exp(-(t**2) / (2 * q) + 1j * w0 * t))
    phase = -1j * 0.5 * b2 * (om - w0) ** 2
    Ew = np.array([np.fft.rfft(5e3 * field(0.0)) * np.exp(phase * zz) for zz in z])
    _luna_file(tmp_path / "o.h5", Ew, z, t, om, "TransModeAvg\n  RealGrid\n  samples: 1024")
    run = X.read_luna(tmp_path / "o.h5")
    assert run["transform_kind"] == "TransModeAvg" and run["complete"] and run["meta"]["git_commit"] == "abc1234"
    assert run["args"] == {"radius": "1.25e-4"} and len(run["meta"]["sourcecode_sha256"]) == 64
    tf = X.luna_time_field(run)
    for i, zz in enumerate(z):
        ref = 5e3 * field(zz)
        assert np.max(np.abs(tf["E"][i] - ref)) < 1e-13 * np.max(np.abs(ref))
    lib = X.luna_to_uppe(run, aeff=2e-8)
    band = np.abs(Ew[0]) > 1e-3 * np.abs(Ew[0]).max()
    back = lib["Ehat"][2][band] * np.exp(phase[band] * z[2])
    assert np.max(np.abs(back - lib["Ehat"][0][band])) < 1e-12 * np.abs(lib["Ehat"][0]).max()
    U = EPS0 * C * dt * np.sum(lib["E"] ** 2, axis=-1) * 2e-8
    assert np.allclose(U, lib["energy"], rtol=1e-12, atol=0) and np.allclose(lib["energy"], lib["energy"][0], rtol=1e-12, atol=0)
    assert np.allclose(lib["spectrum"].sum(axis=-1) * (om[1] - om[0]), lib["energy"], rtol=1e-12, atol=0)
    assert np.allclose(lib["peak_intensity"] * 2e-8, lib["peak_power"], rtol=1e-14, atol=0)
    lib2 = X.luna_to_uppe(run, aeff=8e-8)                     # the field scales as A_eff^(-1/2), the energy not
    assert np.allclose(lib2["E"], lib["E"] / 2, rtol=1e-14, atol=0) and np.array_equal(lib2["energy"], lib["energy"])
    assert "E" not in X.luna_to_uppe(run)                     # no A_eff: the power-based quantities only
    a = X._luna_hilbert(tf["E"][2])                           # the chirp: the instantaneous frequency rises in time
    inst = np.gradient(np.unwrap(np.angle(a)), dt)            # (Luna's analytic signal is exp(+i omega t))
    mid = np.abs(a) > 0.5 * np.abs(a).max()
    assert abs(np.median(inst[mid]) / w0 - 1) < 0.01 and np.polyfit(t[mid], inst[mid], 1)[0] > 0


def test_luna_radial_run_is_transformed_back_by_hankel_jl_s_qdht(tmp_path):
    from ultrafastq.propagation.driver_rzt import EPS0, C
    t, om, dt = _real_grid(512)
    R, N, wb = 3e-3, 48, 4e-4
    q = X.luna_radial_transform(R, N)
    f = np.exp(-(q["r"] ** 2) / wb**2)
    Fk = 0.5 * wb**2 * np.exp(-((q["k"] * wb) ** 2) / 4)      # int exp(-r^2/w^2) J0(k r) r dr
    assert np.max(np.abs(q["forward"] @ f - Fk)) < 1e-14 * Fk.max() and np.max(np.abs(q["inverse"] @ Fk - f)) < 1e-14
    assert abs(q["onaxis"] @ Fk - 1.0) < 1e-14 and abs(np.sum(q["scaleR"] * f**2) - np.sum(q["scaleK"] * Fk**2)) < 1e-14 * wb**2
    pulse = np.exp(-(t**2) / (2 * (8e-15) ** 2)) * np.cos(2.4e15 * t) * 1e10
    Ek = Fk[:, None] * np.fft.rfft(pulse)[None, :]
    trans = f"TransRadial\n  RealGrid\n  samples: 512\n  radial points: {N}\n  aperture: {R}\n  responses: Kerr"
    _luna_file(tmp_path / "r.h5", Ek[None], np.array([0.0]), t, om, trans)
    run = X.read_luna(tmp_path / "r.h5")
    assert run["radial"] == {"N": N, "R": R}
    lib = X.luna_to_uppe(run)
    assert np.max(np.abs(lib["E"][0] - f[:, None] * pulse[None, :])) < 1e-13 * np.abs(pulse).max()
    assert np.max(np.abs(lib["E_axis"][0] - pulse)) < 1e-13 * np.abs(pulse).max()
    U = EPS0 * C * dt * np.sum(pulse**2) * np.pi * wb**2 / 2
    assert abs(lib["energy"][0] / U - 1) < 1e-12 and abs(lib["spectrum"][0].sum() * (om[1] - om[0]) / U - 1) < 1e-12
    assert np.allclose(lib["axis_amplitude"][0], dt * np.conj(np.fft.rfft(pulse)), rtol=0, atol=1e-13 * np.abs(dt * np.fft.rfft(pulse)).max())


def test_luna_what_is_not_implemented_raises(tmp_path):
    t, om, dt = _real_grid(64)
    Ew = np.zeros((2, 3, om.size), complex)
    for kind in ("TransModal\n  modes: 3", "TransFree\n  y grid: -1 to 1, N=3"):
        _luna_file(tmp_path / "m.h5", Ew, np.array([0.0, 1.0]), t, om, kind)
        run = X.read_luna(tmp_path / "m.h5")
        with pytest.raises(NotImplementedError):
            X.luna_to_uppe(run)
        with pytest.raises(NotImplementedError):
            X.luna_time_field(run)
    # an envelope grid: the analytic field ifft(E_omega) exp(i omega0 t), omega in FFT order about omega0
    n, dte = 128, 1e-15
    te = (np.arange(n) - n / 2) * dte
    w0 = 2.0e15
    A = np.exp(-(te**2) / (2 * (10e-15) ** 2)) * np.exp(1j * 0.3)
    ome = w0 + 2 * np.pi * np.fft.fftfreq(n, dte)
    _luna_file(tmp_path / "e.h5", np.fft.fft(A)[None], np.array([0.0]), te, ome, "TransModeAvg\n  EnvGrid", field="envelope",
               extra_grid={"ω0": w0})
    env = X.read_luna(tmp_path / "e.h5")
    an = X.luna_time_field(env)["analytic"][0]
    assert np.max(np.abs(an - A * np.exp(1j * w0 * te))) < 1e-14
    with pytest.raises(NotImplementedError):
        X.luna_to_uppe(env)
    # an interrupted run: z stops increasing
    _luna_file(tmp_path / "i.h5", np.zeros((3, om.size), complex), np.array([0.0, 0.1, 0.0]), t, om, "TransModeAvg")
    part = X.read_luna(tmp_path / "i.h5")
    assert not part["complete"] and part["n_saved"] == 2
    assert X.read_luna(tmp_path / "i.h5", z_indices=[1])["Ew"].shape == (1, om.size)


# --------------------------------------------------------------------------------------------------- registration
def test_register_external_run_writes_references_that_verify(tmp_path, monkeypatch):
    monkeypatch.setattr(I, "_REPO", tmp_path)
    monkeypatch.setattr(I, "DATA", tmp_path / "data")
    (tmp_path / "data").mkdir()
    run = tmp_path / "docs" / "long_runs" / "runs" / "rmt_xe"
    run.mkdir(parents=True)
    _rmt_run(run)
    (run / "logs").mkdir()
    (run / "logs" / "rmt.log").write_text("done\n")
    driver = tmp_path / "docs" / "long_runs" / "runs" / "submit.sh"
    driver.write_text("#!/bin/sh\nmpirun rmt.x\n")
    ref = X.register_external_run("rmt", run, observables=["dipole length and velocity of xenon"],
                                  input_deck={"target": "Xe", "photon_energy_eV": 100.0}, command="mpirun rmt.x",
                                  inputs=[driver], version="git abc", provenance="synthetic")
    assert ref.id == "rmt_rmt_xe" and ref.version == "git abc" and len(ref.inputs) == 1
    paths = [o["path"] for o in ref.outputs]
    assert paths == sorted(paths) and "docs/long_runs/runs/rmt_xe/logs/rmt.log" in paths
    assert all(o["location"] == "repository" for o in ref.outputs) and len(paths) == 8
    refs = I.external_references()                          # the default target: references.json of DATA
    data = json.loads((tmp_path / "data" / "references.json").read_text())
    assert data["schema"] == "ultrafastq independent-code references 1.0" and set(refs) == {"rmt_rmt_xe"}
    assert I.verify_reference("rmt_rmt_xe") == {"ok": True, "missing": [], "changed": [], "unavailable": []}
    with pytest.raises(ValueError, match="exists"):
        X.register_external_run("rmt", run, observables=["x"], input_deck={}, command="c")
    X.register_external_run("rmt", run, observables=["x"], input_deck={}, command="c", replace=True)
    assert len(json.loads((tmp_path / "data" / "references.json").read_text())["references"]) == 1
    (run / "logs" / "rmt.log").write_text("changed\n")
    assert I.verify_reference("rmt_rmt_xe")["changed"] == ["docs/long_runs/runs/rmt_xe/logs/rmt.log"]
    with pytest.raises(KeyError):
        X.register_external_run("mma", run, observables=["x"], input_deck={}, command="c", out=tmp_path / "o.json")
    outside = tmp_path.parent / f"{tmp_path.name}_outside"
    outside.mkdir()
    (outside / "f").write_text("1")
    with pytest.raises(ValueError, match="neither"):
        X.register_external_run("luna", outside, observables=["x"], input_deck={}, command="c", out=tmp_path / "o.json")
    with pytest.raises(ValueError, match="outside the run directory"):
        X.register_external_run("luna", run, observables=["x"], input_deck={}, command="c", out=run / "refs.json")
    pkg = tmp_path / "pkg"                                    # a run stored in the package: location "package"
    monkeypatch.setattr(I, "_PACKAGE", pkg)
    (pkg / "benchmarks" / "data" / "external" / "luna_c10").mkdir(parents=True)
    (pkg / "benchmarks" / "data" / "external" / "luna_c10" / "run.h5").write_bytes(b"\x89HDF")
    ref = X.register_external_run("luna", pkg / "benchmarks" / "data" / "external" / "luna_c10", observables=["E(r, t)"],
                                  input_deck={"gas": "Ar"}, command="julia run.jl", out=tmp_path / "p.json")
    assert ref.outputs[0] == {"path": "benchmarks/data/external/luna_c10/run.h5", "location": "package",
                              "sha256": ref.outputs[0]["sha256"]} and I.verify_reference(ref)["ok"]


def test_the_codes_of_gate_g2_are_registered():
    for key, name, ref in (("rmt", "RMT", "brown2020"), ("trecx", "tRecX", "scrinzi2022"), ("etraj", "eTraj.jl", "zhu2025"),
                           ("luna", "Luna.jl", "brahms2026")):
        c = I.CODES[key]
        assert c.name == name and c.reference == ref and c.kind == "stored outputs" and c.independent
        assert I.installed_version(c) is None                 # no version: each run records its own


def test_the_format_checks_hold():
    r = X.format_checks()
    assert r["rmt"]["round_trip"] == 0.0 and r["trecx"]["round_trip"] == 0.0 and r["rmt"]["layout_ok"] and r["trecx"]["grammar_ok"]
    assert max(r["rmt"]["spectrum_length"], r["rmt"]["spectrum_velocity"], r["trecx"]["dipole_spectrum"]) < 1e-13
    assert r["registration"]["ok"] and r["registration"]["change_found"]
    if r["h5py"]:
        assert r["etraj"]["round_trip"] == 0.0 and r["luna"]["round_trip"] == 0.0 and r["etraj"]["formats_ok"]
        assert r["etraj"]["probability"] < 1e-13 and r["etraj"]["bin_rule"] <= 1.0
        assert abs(r["etraj"]["axis_offset_bins"] - 1.0) < 1e-12
        assert max(r["luna"]["gvd"], r["luna"]["radial"], r["luna"]["library_propagation"]) < 1e-13
        assert r["registration"]["references"] == 4
