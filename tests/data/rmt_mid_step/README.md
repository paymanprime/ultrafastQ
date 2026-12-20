# RMT's layout of the field and the dipole

Three files of RMT's own test run `t3` (xenon, three targets, a 10 a.u. weak pulse from `EField.inp`), from the build of
RMT (git b8090be, gitlab.com/Uk-amor/RMT/rmt) that the cluster operator made for the atom and medium engines on
Princeton Della (2026-10-18; `ultrafastQ_phaseB_results.zip`, `external_build/rmt/tests/t3`): `input.conf`,
`EField.xet300000000` (the field, written at t + Δt/2 with Δt = 0.01) and `expec_z_all.xet300000000` (the dipole length,
written at t), every 0.2 a.u. They are numbers produced by RMT, kept unmodified so that
`tests/test_hf_poisson_rmt_reader.py` reads RMT's real layout: the field is not on the dipole's samples, and the reader
takes the constant offset of 0.005 a.u. between them.