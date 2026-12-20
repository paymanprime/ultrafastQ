# SPDX-License-Identifier: MIT
"""The runners of the independent codes: the inputs they write, the run where the code installs (a stand-in executable
that writes the code's output format), and "prepared" where it does not. The three inputs the independent-code runs'
Octopus 15.1 and SALMON 2.2.2 rejected (the obsolete ``Units``, a box that is no whole number of grid steps, ``nelec`` =
Z for pseudopotentials of eight valence electrons)."""
import os
import stat

import numpy as np

from ultrafastq.benchmarks.independent import runners
from ultrafastq.benchmarks.independent.external_outputs import read_rmt_input


def test_octopus_inputs_of_a_kick_and_of_the_library_pulse():
    kick = runners.octopus_inputs(runners.TDDFTCase("Ne", kind="kick", kick=0.005, dt=0.025, t_end=100.0))
    assert "CalculationMode = gs" in kick["gs"] and "CalculationMode = td" in kick["td"]
    assert "TDDeltaStrength = 0.005" in kick["td"] and "TDMaxSteps = 4000" in kick["td"]
    pulse = runners.octopus_inputs(runners.TDDFTCase("He", kind="pulse", E0=0.0534, omega=0.057, n_cycles=4.0))
    assert "%TDExternalFields" in pulse["td"] and "electric_field | 0 | 0 | 1 | omega" in pulse["td"]
    assert "E0 = 0.0534" in pulse["td"] and "T_pulse = %.10g" % (2 * np.pi * 4.0 / 0.057) in pulse["td"]


def test_salmon_namelists_parse():
    case = runners.TDDFTCase("Ar", kind="pulse", E0=0.05, omega=0.057, n_cycles=2.0, dt=0.05, t_end=300.0, label="ar")
    for stage in ("dft", "tddft"):
        text = runners.salmon_input(case, stage=stage, pseudo_file="./Ar.psp8")
        nml = read_rmt_input_from_text(text)
        assert nml["theory"] == ("dft" if stage == "dft" else "tddft_pulse")
        assert nml["nelec"] == 8 and nml["nstate"] == 4 and nml["izatom(1)"] == 18      # Ar's pseudopotential: zion 8
        n, al = runners.salmon_box(case)
        assert abs(nml["al"][0] - al) < 1e-12 and abs(al / case.spacing - n) < 1e-9 and al >= 2 * case.box_radius
        if stage == "tddft":
            assert nml["ae_shape1"] == "Acos2" and abs(nml["i_wcm2_1"] / (0.05**2 * 3.50944758e16) - 1) < 1e-6
            assert nml["nt"] == 4 * 6000 and nml["dt"] == 0.0125             # the case's 0.05 divided for SALMON's propagator


def read_rmt_input_from_text(text, tmp=None):
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".inp", delete=False) as fh:
        fh.write(text)
        name = fh.name
    try:
        return read_rmt_input(name)
    finally:
        os.unlink(name)


def test_run_without_the_code_prepares_the_inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    out = runners.run(runners.TDDFTCase("He"), "octopus", tmp_path / "oct")
    assert out["status"] == "prepared"
    assert (tmp_path / "oct" / "inp.gs").exists() and (tmp_path / "oct" / "run_meta.json").exists()
    assert runners.run_trecx(tmp_path / "case.inp")["status"] == "prepared"


def test_run_with_a_stand_in_octopus_reads_its_multipoles(tmp_path):
    """A stand-in executable writes td.general/multipoles in Octopus's format (the header of the tutorial, eV and
    angstrom): the runner runs both stages and reads the dipole back in atomic units (1e-10)."""
    from ultrafastq.benchmarks.independent.tddft_outputs import BOHR_ANGSTROM, HARTREE_EV
    t = 0.1 * np.arange(50)
    d = 1e-3 * np.sin(0.7 * t)
    rows = "\n".join(f"{i:8d} {t[i] / HARTREE_EV: .12E} {2.0: .12E} {0.0: .12E} {0.0: .12E} {d[i] * BOHR_ANGSTROM: .12E}" for i in range(t.size))
    fake = tmp_path / "octopus"
    fake.write_text("#!/bin/sh\nmkdir -p td.general\ncat > td.general/multipoles <<'EOF'\n"
                    "#  Iter  t  Electronic charge(1)  <x>(1)  <y>(1)  <z>(1)\n"
                    "#  [Iter n.]  [hbar/eV]  [-]  [A]  [A]  [A]\n" + rows + "\nEOF\n", encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    out = runners.run(runners.TDDFTCase("He"), "octopus", tmp_path / "run", executable=fake)
    assert out["status"] == "ran" and [x["returncode"] for x in out["logs"]] == [0, 0]
    assert np.max(np.abs(out["t"] - t)) < 1e-10 and np.max(np.abs(out["dipole"] - d)) < 1e-12


def test_octopus_inputs_write_no_units_variable():
    """Octopus 14 and later stop on ``Units`` ("The 'Units' variable is obsolete. Now Octopus always works in atomic
    units", the cluster's gs.log): the runner writes none, and the inputs stay in atomic units."""
    for kind in ("kick", "pulse"):
        texts = runners.octopus_inputs(runners.TDDFTCase("Ne", kind=kind, E0=0.0534, kick=0.005))
        for text in texts.values():
            assert not any(line.strip().startswith("Units") for line in text.splitlines())
            assert "Spacing = 0.3" in text and "Radius = 20" in text


def test_salmon_box_and_valence(tmp_path):
    case = runners.TDDFTCase("Ne", box_radius=20.0, spacing=0.3, kind="kick", kick=0.005)
    assert runners.salmon_box(case) == (134, 134 * 0.3)
    assert runners.salmon_box(runners.TDDFTCase("Ne", box_radius=15.0, spacing=0.3))[0] == 100
    psp = tmp_path / "Ne.psp8"
    psp.write_text("Ne    ONCVPSP-3.3.0  r_core=   1.30000   1.30000\n     10.0000      8.0000      170921    zatom,zion,pspd\n")
    assert runners.pseudo_valence(psp) == 8
    nml = read_rmt_input_from_text(runners.salmon_input(case, stage="dft", pseudo_file=str(psp)))
    assert nml["nelec"] == 8 and nml["nstate"] == 4 and abs(nml["al"][0] - 40.2) < 1e-9 and abs(nml["dl"][0] - 0.3) < 1e-12
    assert read_rmt_input_from_text(runners.salmon_input(case, stage="dft", valence=10))["nelec"] == 10
    import pytest
    with pytest.raises(ValueError):
        runners.salmon_input(runners.TDDFTCase("Kr"), stage="dft", pseudo_file=str(tmp_path / "missing.psp8"))
    with pytest.raises(ValueError):
        runners.salmon_input(case, stage="dft", valence=11)
    meta = runners.prepare(case, "salmon", tmp_path / "sal", pseudo_file=str(psp))
    assert meta["valence"] == 8 and meta["grid"] == {"n": 134, "al": 134 * 0.3, "dl": 0.3}


def test_the_inputs_the_cluster_rejected_are_corrected():
    """The inputs that the independent-code runs used (docs/long_runs/2026-11-03_independent_codes/data/raw/pc2.json) hold the three
    rejected settings; the runner's inputs of the same cases hold none of them."""
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "docs/long_runs/2026-11-03_independent_codes/data/raw/pc2.json"
    if not p.is_file():
        import pytest
        pytest.skip("the extracts of the independent-code runs are not in this checkout")
    inputs = json.loads(p.read_text())["tddft"]["inputs"]
    old_oct = inputs["Ne_kick_octopus/inp.gs"]
    old_sal = inputs["Ne_kick_salmon/Ne_kick_dft.inp"]
    assert "Units = atomic" in old_oct and "nelec = 10" in old_sal and "al = 40.000000d0" in old_sal
    case = runners.TDDFTCase("Ne", kind="kick", kick=0.005, dt=0.025, t_end=1000.0, label="Ne_kick")
    new_oct = runners.octopus_inputs(case)["gs"]
    new_sal = runners.salmon_input(case, stage="dft", pseudo_file="./missing.psp8")
    assert "Units" not in new_oct and "PseudopotentialSet = pseudodojo_lda" in new_oct
    assert new_oct.replace("PseudopotentialSet = pseudodojo_lda", "").replace("\n", "") == old_oct.replace("Units = atomic", "").replace("\n", "")
    assert "nelec = 8" in new_sal and "al = 40.200000d0" in new_sal


def test_octopus_inputs_name_a_pseudopotential_set_with_the_noble_gases():
    """Octopus 15.1 stopped in the ground state ("Species Ne not found in default pseudopotential set", the cluster's
    gs.log): both inputs name the LDA set that holds neon and argon, with the LDA functional unchanged."""
    for kind in ("kick", "pulse"):
        texts = runners.octopus_inputs(runners.TDDFTCase("Ne", kind=kind, E0=0.0534, kick=0.005))
        for text in texts.values():
            assert "PseudopotentialSet = pseudodojo_lda" in text.splitlines()
            assert "XCFunctional = lda_x + lda_c_pz" in text.splitlines()


def test_salmon_tddft_stage_finds_the_ground_state(tmp_path):
    """SALMON 2.2.2 stopped in the TDDFT stage ("Cannot open file 'restart/info.bin'", the cluster's tddft.log): its DFT
    stage writes data_for_restart/.  A stand-in SALMON that does the same runs both stages through the runner."""
    assert runners.salmon_restart_directory(tmp_path) is False            # nothing to link before the DFT stage
    fake = tmp_path / "salmon"
    fake.write_text("#!/bin/sh\ninput=$(cat)\ncase \"$input\" in\n"
                    "  *\"theory = 'dft'\"*) mkdir -p data_for_restart && echo ok > data_for_restart/info.bin ;;\n"
                    "  *) test -f restart/info.bin || { echo \"Cannot open file 'restart/info.bin'\" >&2; exit 2; }\n"
                    "     printf '# Real time calculation\\n# 1:Time[a.u.] 2:ddm_e_x[a.u.] 3:ddm_e_y[a.u.] 4:ddm_e_z[a.u.]\\n"
                    "0.0 0.0 0.0 0.0\\n0.1 0.0 0.0 1.0e-3\\n' > ne_rt.data ;;\nesac\n", encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    case = runners.TDDFTCase("Ne", kind="kick", kick=0.005, dt=0.1, t_end=0.2, label="ne")
    out = runners.run(case, "salmon", tmp_path / "run", executable=fake, valence=8)
    assert [x["returncode"] for x in out["logs"]] == [0, 0], out
    assert (tmp_path / "run" / "restart").is_symlink() and (tmp_path / "run" / "restart" / "info.bin").exists()
    assert runners.salmon_restart_directory(tmp_path / "run") is False     # the link is made once
    assert "ln -s data_for_restart restart" in out["meta"]["stages"][1]["command"]


def test_octopus_15_units_row_with_an_unbracketed_unit(tmp_path):
    """Octopus 15.1 writes the units row of td.general/multipoles with one unit outside brackets ("Electrons"): five
    bracketed units for six labels.  The reader takes the row column by column and converts the time and the dipole."""
    from ultrafastq.benchmarks.independent.tddft_outputs import octopus_dipole_series, read_octopus_table
    p = tmp_path / "multipoles"
    p.write_text("################################################################################\n"
                 "# Iter               t              Electronic charge(1)           <x>(1)                  <y>(1)                  <z>(1)         \n"
                 "#[Iter n.]        [hbar/H]               Electrons                  [b]                     [b]                     [b]           \n"
                 "################################################################################\n"
                 "       0    0.000000000000e+00    8.000000000000e+00    0.0e+00    0.0e+00    1.000000000000e-03\n"
                 "       1    2.500000000000e-02    8.000000000000e+00    0.0e+00    0.0e+00    2.000000000000e-03\n", encoding="utf-8")
    table = read_octopus_table(p)
    assert table["units"] == ["Iter n.", "hbar/H", "Electrons", "b", "b", "b"]
    s = octopus_dipole_series(table)
    assert np.allclose(s["t"], [0.0, 0.025]) and np.allclose(s["dipole"], [1e-3, 2e-3])


def test_acceptance_of_the_runs_the_cluster_returned(tmp_path):
    """The ground states and the energies of the kicked runs of neon and argon as Octopus 15.1 and SALMON 2.2.2 wrote
    them (docs/long_runs/2026-11-29_convergence_partners): Octopus's are accepted, SALMON's argon is not (its 3p shell is
    split by 6e-3 hartree), the two codes' p levels differ by 0.010 (Ne) and 0.042 hartree (Ar), and SALMON's energy
    drifts by 12 % (Ne) and 17-fold (Ar) of what the kick gave."""
    from ultrafastq.benchmarks.independent import tddft_outputs as T
    octo = {"Ne": (-1.324683, -0.497088), "Ar": (-0.891728, -0.381692)}
    salmon = {"Ne": (-1.315798241158804, -0.4869044528298201, -0.4869044515708973, -0.4869044504030728),
              "Ar": (-0.8519586983477554, -0.3433182569855110, -0.3372569178553361, -0.3372569116973893)}
    energy = {"Ne": (-33.3850736389197, -33.3849548324045, -33.3849548554028, -33.3849408804823),
              "Ar": (-22.5364299500864, -22.5363393808239, -22.5363390805121, -22.5347796626288)}
    verdict = {}
    for atom in ("Ne", "Ar"):
        d = tmp_path / f"{atom}_octopus" / "static"
        d.mkdir(parents=True)
        s_, p_ = octo[atom]
        (d / "info").write_text("Eigenvalues [H]\n #st  Spin   Eigenvalue      Occupation\n"
                                + "".join(f"   {i + 1}   --   {e: .6f}       2.000000\n" for i, e in enumerate((s_, p_, p_, p_)))
                                + "\nEnergy [H]:\n      Total       =       -33.39304784\n", encoding="utf-8")
        o = T.ground_state_checks(**{k: v for k, v in zip(("eigenvalues", "occupations"), T.read_octopus_eigenvalues(d / "info").values())})
        f = tmp_path / f"{atom}_kick_eigen.data"
        f.write_text("#esp: single-particle energies (eigen energies)\n# 1:io, 2:esp[a.u.], 3:occ\n"
                     + "".join(f"     {i + 1}  {e: .16E}   0.2000000000000000E+001\n" for i, e in enumerate(salmon[atom])), encoding="utf-8")
        e = T.read_salmon_eigenvalues(f)
        s = T.ground_state_checks(e["eigenvalues"], e["occupations"])
        g = tmp_path / f"{atom}_kick_rt_energy.data"
        e0, e1, e2, e3 = energy[atom]
        g.write_text("# Real time calculation: \n# 1:Time[a.u.] 2:Eall[a.u.] 3:Eall-Eall0[a.u.] \n"
                     + "".join(f"  {t: .8f} {x: .15E} {x - e0: .15E}\n" for t, x in ((0.0, e0), (0.25, e1), (1.0, e2), (1000.0, e3))), encoding="utf-8")
        r = T.read_salmon_energy(g)
        c = T.energy_conservation(r["t"], r["energy"])
        verdict[atom] = (o, s, T.ground_states_agree(o, s), c)
    for atom in ("Ne", "Ar"):
        o, s, both, c = verdict[atom]
        assert o["accepted"] and o["p_splitting"] == 0.0
        assert not both["agree"] and not c["conserved"]
    assert verdict["Ne"][1]["accepted"] and abs(verdict["Ne"][2]["p_difference"] - 0.0102) < 2e-4
    assert not verdict["Ar"][1]["accepted"] and abs(verdict["Ar"][1]["p_splitting"] - 6.06e-3) < 1e-5
    assert abs(verdict["Ar"][2]["p_difference"] - 0.0424) < 2e-4
    assert abs(verdict["Ne"][3]["relative_drift"] - 0.1177) < 2e-3 and 16.0 < verdict["Ar"][3]["relative_drift"] < 18.0


def test_a_run_reports_its_acceptance(tmp_path):
    """The stand-in SALMON that writes a split p shell and an energy that grows: the runner reads both and does not
    accept the run; without those files it makes no statement."""
    fake = tmp_path / "salmon"
    fake.write_text("#!/bin/sh\ninput=$(cat)\ncase \"$input\" in\n"
                    "  *\"theory = 'dft'\"*) mkdir -p data_for_restart && echo ok > data_for_restart/info.bin\n"
                    "     printf '# 1:io, 2:esp[a.u.], 3:occ\\n1 -0.85 2.0\\n2 -0.343 2.0\\n3 -0.337 2.0\\n4 -0.337 2.0\\n' > ar_eigen.data ;;\n"
                    "  *) printf '# Real time calculation\\n# 1:Time[a.u.] 2:ddm_e_x[a.u.] 3:ddm_e_y[a.u.] 4:ddm_e_z[a.u.]\\n"
                    "0.0 0.0 0.0 0.0\\n0.1 0.0 0.0 1.0e-3\\n' > ar_rt.data\n"
                    "     printf '# 1:Time[a.u.] 2:Eall[a.u.] 3:Eall-Eall0[a.u.]\\n0.0 -22.5 0.0\\n1.0 -22.4999 1e-4\\n"
                    "2.0 -22.4999 1e-4\\n50.0 -22.4990 1e-3\\n' > ar_rt_energy.data ;;\nesac\n", encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    case = runners.TDDFTCase("Ar", kind="kick", kick=0.005, dt=0.1, t_end=0.2, label="ar")
    out = runners.run(case, "salmon", tmp_path / "run", executable=fake, valence=8)
    a = out["acceptance"]
    assert out["status"] == "ran" and a["accepted"] is False
    assert not a["ground_state"]["accepted"] and abs(a["ground_state"]["p_splitting"] - 6e-3) < 1e-12
    assert not a["energy"]["conserved"] and abs(a["energy"]["relative_drift"] - 9.0) < 1e-6
    assert runners.acceptance("salmon", tmp_path / "nothing", out["meta"]) == {"accepted": None}


def _kicked(w0=1.8, f0=0.6, g=0.02, kick=0.01, accepted=True, p=-0.4971, drift=0.001):
    t = np.arange(0.0, 400.0, 0.05)
    d = -kick * f0 / w0 * np.sin(w0 * t) * np.exp(-g * t)
    acc = {"ground_state": {"s": -1.32, "p": p, "p_splitting": 0.0, "accepted": True},
           "energy": {"relative_drift": drift, "conserved": drift <= 0.01}, "accepted": accepted}
    return {"status": "ran", "t": t, "dipole": d, "meta": {"case": {"kick": kick}}, "acceptance": acc}


def test_kick_cross_section_of_a_damped_oscillator():
    from ultrafastq.benchmarks.independent.runners import kick_cross_section
    r = _kicked()
    w = np.linspace(1.0, 3.0, 41)
    g = 0.02 + 0.005                                                   # the oscillator's damping and the window's
    exact = 4 * np.pi / 137.035999084 * w * np.imag(0.6 / (1.8**2 - (w + 1j * g) ** 2))
    assert np.max(np.abs(kick_cross_section(r["t"], r["dipole"], 0.01, w) - exact)) < 2e-3 * np.max(exact)


def test_kicked_runs_are_compared_only_when_both_are_accepted():
    from ultrafastq.benchmarks.independent.runners import compare_kicks
    a = _kicked()
    same = compare_kicks(a, _kicked(f0=0.61))
    assert same["compared"] and same["agree"] and abs(same["relative_rms"] * 61 - 1) < 0.05
    far = compare_kicks(a, _kicked(w0=1.9))
    assert far["compared"] and not far["agree"]
    drifting = _kicked(accepted=False, drift=0.12)
    out = compare_kicks(a, drifting)
    assert out["compared"] is False and "the second run is not accepted" in out["why"] and "0.12" in out["why"]
    other = compare_kicks(a, _kicked(p=-0.4869))                           # the cluster's neon: 1.0e-2 hartree apart
    assert other["compared"] is False and "ground states differ" in other["why"]
    assert compare_kicks({"status": "failed"}, a)["compared"] is False
    bare = {k: v for k, v in _kicked(f0=0.61).items() if k != "acceptance"}     # a code version without the outputs
    assert compare_kicks(a, bare)["compared"]


def test_salmon_runs_at_a_step_its_propagator_holds():
    """SALMON's default propagator expands exp(-i H dt) to fourth order over the whole step: stable up to 2 sqrt(2) over
    the largest eigenvalue of H. At a spacing of 0.3 bohr the kinetic energy alone allows 0.026 a.u., and the cluster's
    runs at 0.025 gained energy after the kick. The runner divides the case's step so that half the bound holds, and
    keeps the case's duration."""
    assert runners.taylor_step_bound(0.3) == pytest_approx(0.0261, 2e-3) and runners.taylor_step_bound(0.15) == pytest_approx(0.0261 / 4, 2e-3)
    case = runners.TDDFTCase("Ne", spacing=0.3, dt=0.025, t_end=1000.0, kick=0.005, label="Ne_kick")
    dt, n = runners.salmon_time_step(case)
    assert n == 2 and dt == 0.0125 and dt <= 0.5 * runners.taylor_step_bound(0.3)
    nml = read_rmt_input_from_text(runners.salmon_input(case, stage="tddft", valence=8))
    assert nml["dt"] == 0.0125 and nml["nt"] == 2 * case.steps() and nml["nt"] * nml["dt"] == 1000.0
    fine = runners.TDDFTCase("Ne", spacing=0.2, dt=0.025, t_end=100.0, kick=0.005)
    assert runners.salmon_time_step(fine) == (0.005, 5)
    small = runners.TDDFTCase("Ne", spacing=0.3, dt=0.01, t_end=100.0, kick=0.005)
    assert runners.salmon_time_step(small) == (0.01, 1)


def pytest_approx(value, rel):
    import pytest
    return pytest.approx(value, rel=rel)


def _psp8(path, *, zion=8.0, rows=50, step=0.08, core=False):
    """A small psp8 file of the layout ONCVPSP writes: s and p channels of two projectors each, the local potential
    (-zion erf(r)/r, the Coulomb tail from about 3 bohr on), optionally a model core density, the valence density."""
    from math import erf
    r = step * np.arange(rows)

    def num(x):
        return f"{x:21.13E}".replace("E", "D")

    lines = ["X    a small psp8 table", f"   10.0000      {zion:.4f}      171101    zatom,zion,pspd",
             f"8   -1012   1     4   {rows}     0    pspcod,pspxc,lmax,lloc,mmax,r2well",
             f"{r[-1]:.8f}  {7.0 if core else 0.0:.8f}  0.00000000    rchrg fchrg qchrg", "2     2     0     0     0    nproj",
             "1     1           extension_switch"]
    for ll in (0, 1):
        lines.append(f"{ll:4d}" + num(1.5 + ll) + num(-0.25))
        lines += [f"{i + 1:6d}" + num(x) + num(x ** (ll + 1) * np.exp(-4.0 * x * x)) + num(x ** (ll + 1) * (1.0 - x) * np.exp(-4.0 * x * x))
                  for i, x in enumerate(r)]
    lines.append("    4")
    lines += [f"{i + 1:6d}" + num(x) + num(-zion * (erf(x) / x if x > 0 else 2.0 / np.sqrt(np.pi))) for i, x in enumerate(r)]
    if core:
        lines += [f"{i + 1:6d}" + num(x) + "".join(num(v * np.exp(-x * x)) for v in (3.0, -1.0, 0.5, 0.1, 0.0)) for i, x in enumerate(r)]
    lines += [f"{i + 1:6d}" + num(x) + num(4.0 * np.exp(-x)) + num(0.0) + num(0.0) for i, x in enumerate(r)]
    lines += ["<INPUT>", "# what generated the table", "</INPUT>", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return r


def test_salmon_box_has_an_even_number_of_points():
    """SALMON 2.2.2 could not write the ground state of a box with 267 points per edge (0.15 bohr in 2 x 20 bohr):
    the runner gives 268; the boxes of the other spacings were even and stay as they were."""
    n = {h: runners.salmon_box(runners.TDDFTCase("Ne", box_radius=20.0, spacing=h))[0] for h in (0.3, 0.25, 0.2, 0.15)}
    assert n == {0.3: 134, 0.25: 160, 0.2: 200, 0.15: 268}
    for box in (12.0, 15.0, 20.0, 33.0):
        for h in (0.3, 0.27, 0.2, 0.15, 0.11):
            m, al = runners.salmon_box(runners.TDDFTCase("Ne", box_radius=box, spacing=h))
            assert m % 2 == 0 and al >= 2 * box - 1e-9 and al - 2 * box < 2 * h + 1e-9 and abs(al - m * h) < 1e-12


def test_psp8_tables_are_read_and_continued_with_the_coulomb_tail(tmp_path):
    for core in (False, True):
        src = tmp_path / f"X{int(core)}.psp8"
        r = _psp8(src, core=core)
        p = runners.read_psp8(src)
        assert p["zion"] == 8.0 and p["lmax"] == 1 and p["lloc"] == 4 and p["mmax"] == 50 and p["nproj"] == [2, 2]
        assert np.allclose(p["r"], r) and abs(p["step"] - 0.08) < 1e-12 and p["ekb"] == {0: [1.5, -0.25], 1: [2.5, -0.25]}
        assert p["projectors"][1].shape == (50, 2) and (p["core"] is not None) == core
        assert np.allclose(p["valence"], np.exp(-r) / np.pi, rtol=1e-12)
        info = runners.extend_psp8(src, tmp_path / "long.psp8", 12.0)
        q = runners.read_psp8(tmp_path / "long.psp8")
        assert info["rows"] == 50 and info["rows_written"] == q["mmax"] == 151 and abs(info["extended_to"] - 12.0) < 1e-12
        assert abs(info["table_ended_at"] - 3.92) < 1e-12 and info["coulomb_tail_at_the_end"] < 1e-5
        assert np.array_equal(q["vloc"][:50], p["vloc"]) and np.allclose(q["vloc"][50:] * q["r"][50:], -8.0, rtol=0, atol=1e-11)
        for ll in (0, 1):
            assert np.array_equal(q["projectors"][ll][:50], p["projectors"][ll]) and not q["projectors"][ll][50:].any()
        assert np.array_equal(q["valence"][:50], p["valence"]) and not q["valence"][50:].any()
        if core:
            assert np.array_equal(q["core"][:50], p["core"]) and not q["core"][50:].any()
        assert q["ekb"] == p["ekb"] and q["lines"][q["rest"]:] == p["lines"][p["rest"]:]          # the generator's record is kept
        assert runners.pseudo_valence(tmp_path / "long.psp8") == 8
        # a table that already reaches the radius is copied row for row
        same = runners.extend_psp8(src, tmp_path / "same.psp8", 2.0)
        assert same["rows_written"] == 50 and np.array_equal(runners.read_psp8(tmp_path / "same.psp8")["vloc"], p["vloc"])
    import pytest
    bad = tmp_path / "bad.psp8"
    bad.write_text((tmp_path / "X0.psp8").read_text().replace("8   -1012   1     4   50", "8   -1012   1     1   50"))
    with pytest.raises(ValueError):
        runners.read_psp8(bad)                                   # the local potential in an angular channel
    (tmp_path / "short.psp8").write_text("a\nb\n")
    with pytest.raises(ValueError):
        runners.read_psp8(tmp_path / "short.psp8")              # not a pseudopotential table


def test_salmon_reads_the_pseudopotential_with_its_coulomb_tail(tmp_path):
    """SALMON 2.2.2 takes a psp8 file's local potential as zero beyond its table when the system is isolated: the
    inputs name a copy whose table reaches the corner of the box; without the file, or when asked not to, they name
    the file given and the meta says why."""
    d = tmp_path / "run"
    d.mkdir()
    _psp8(d / "pseudo.psp8")
    case = runners.TDDFTCase("Ne", box_radius=10.0, spacing=0.4, kind="kick", kick=0.005, label="ne")
    meta = runners.prepare(case, "salmon", d)
    ps = meta["pseudopotential"]
    n, al = runners.salmon_box(case)
    assert ps["extended"] and ps["file"] == "pseudo_coulomb_tail.psp8" and ps["source"] == "pseudo.psp8" and len(ps["sha256"]) == 64
    assert ps["extended_to"] >= 0.5 * np.sqrt(3.0) * al + 2.0 and abs(ps["table_ended_at"] - 3.92) < 1e-12
    for stage in ("dft", "tddft"):
        nml = read_rmt_input_from_text((d / f"ne_{stage}.inp").read_text())
        assert nml["file_pseudo(1)"] == "./pseudo_coulomb_tail.psp8" and nml["nelec"] == 8
    q = runners.read_psp8(d / "pseudo_coulomb_tail.psp8")
    assert q["r"][-1] >= 0.5 * np.sqrt(3.0) * al and abs(q["vloc"][-1] * q["r"][-1] + 8.0) < 1e-11
    assert read_rmt_input_from_text((d / "ne_dft.inp").read_text())["nscf"] == 1000
    off = runners.prepare(case, "salmon", tmp_path / "off", pseudo_file=str(d / "pseudo.psp8"), coulomb_tail=False)
    assert off["pseudopotential"] == {"extended": False, "why": "coulomb_tail=False"}
    assert read_rmt_input_from_text((tmp_path / "off" / "ne_dft.inp").read_text())["file_pseudo(1)"] == str(d / "pseudo.psp8")
    absent = runners.prepare(case, "salmon", tmp_path / "absent")
    assert absent["pseudopotential"]["extended"] is False and "zero beyond its table" in absent["pseudopotential"]["why"]
    assert read_rmt_input_from_text((tmp_path / "absent" / "ne_dft.inp").read_text())["file_pseudo(1)"] == "./pseudo.psp8"


def test_a_ground_state_whose_iterations_ran_out_is_not_accepted(tmp_path):
    """The lines Octopus 15.1 and SALMON 2.2.2 write about their self-consistency
    (docs/long_runs/2026-12-13_ladder_and_tddft_ground_states): SALMON's neon at 0.3 bohr converged in 89 iterations,
    its argon at 0.2 bohr ended at 2.1e-9 after the 300 it was given."""
    from ultrafastq.benchmarks.independent import tddft_outputs as T
    info = tmp_path / "info"
    info.write_text("******* Grid *******\nSCF converged in   34 iterations\n\nEigenvalues [H]\n", encoding="utf-8")
    assert T.scf_convergence("octopus", info) == {"converged": True, "iterations": 34}
    info.write_text("SCF *not* converged after  300 iterations\n", encoding="utf-8")
    assert T.scf_convergence("octopus", info) == {"converged": False}
    log = tmp_path / "dft.log"
    log.write_text(" iter = 89\n  #GS converged at    89  : 0.70418644E-09\n", encoding="utf-8")
    assert T.scf_convergence("salmon", log) == {"converged": True, "iterations": 89, "residual": 0.70418644e-9}
    log.write_text("  #GS does not converged : 0.21439258E-08\n", encoding="utf-8")
    assert T.scf_convergence("salmon", log) == {"converged": False, "residual": 0.21439258e-8}
    log.write_text("nothing about the ground state\n", encoding="utf-8")
    assert T.scf_convergence("salmon", log) == {"converged": None}
    # the runner's acceptance: a degenerate p shell from a ground state that did not converge is not accepted
    d = tmp_path / "run"
    d.mkdir()
    (d / "ne_eigen.data").write_text("# 1:io, 2:esp[a.u.], 3:occ\n1 -1.3171 2.0\n2 -0.4871 2.0\n3 -0.4871 2.0\n4 -0.4871 2.0\n", encoding="utf-8")
    meta = {"case": {"label": "ne", "kind": "kick"}}
    assert runners.acceptance("salmon", d, meta)["accepted"] is True          # no log: the eigenvalues alone
    (d / "dft.log").write_text("  #GS does not converged : 0.21804213E-08\n", encoding="utf-8")
    a = runners.acceptance("salmon", d, meta)
    assert a["ground_state"]["accepted"] and a["scf"] == {"converged": False, "residual": 0.21804213e-8} and a["accepted"] is False
    (d / "dft.log").write_text("  #GS converged at   273  : 0.82199310E-09\n", encoding="utf-8")
    assert runners.acceptance("salmon", d, meta)["accepted"] is True
