# Henke atomic scattering factors

The files `<element>.nff` hold the photon energy (eV), f1 and f2 of the atomic scattering factors of B. L. Henke,
E. M. Gullikson and J. C. Davis, "X-ray interactions: photoabsorption, scattering, transmission, and reflection at
E = 50-30000 eV, Z = 1-92", Atomic Data and Nuclear Data Tables 54, 181-342 (1993), as maintained by the Center for
X-Ray Optics, Lawrence Berkeley National Laboratory (https://henke.lbl.gov/optical_constants/). `read.me` is the tables'
own description (columns, the relativistic correction of f1, the index and the cross-section).

The tables were taken unchanged from the public-domain Python package `periodictable` 2.1.0 (module
`periodictable/xsf`), for the elements H, He, C, N, O, Ne, Al, Ar, Kr, Zr and Xe. In `read.me` the line that gives a
contact address points to the tables' page instead; nothing else in it is changed. ultrafastQ reads the tables in
`ultrafastq.propagation.xuv_optics`.
