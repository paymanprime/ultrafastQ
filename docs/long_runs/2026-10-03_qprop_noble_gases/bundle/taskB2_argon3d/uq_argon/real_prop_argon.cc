// ultrafastQ cluster tasks 3/4: real-time propagation of 3D hydrogen (Qprop 3.2, velocity gauge, linear polarization
// along z, m = 0) in the library's pulse, with the observables of TDSE3D_SPEC.md section 2.
//
// Reads  initial.param (ground-state grid, as Qprop's imag_prop) and uq.param:
//   E0 omega n-cycles  delta-r  ell-grid-size  r-abs  imag-width  imag-ampl  delta-t  samples-per-cycle  init-wf-filename
// The time step is shrunk slightly so that tau is an integer number of steps and the sample stride k (steps between
// samples, k*dt <= T/samples-per-cycle) divides it: samples lie at t_j = j*k*dt, j = 0..N/k, last one at tau exactly.
// Writes (in ./dat/):
//   uq_obser.dat   t  <z>  a_qprop  a_atom  E(t)  P_ground  norm        (one line per sample)
//                  a_qprop = Qprop's accel_z (Ehrenfest: -<dV/dr cos theta> minus its field term d A/dt),
//                  a_atom  = -<dV/dr cos theta> alone
//   uq_final.dat   norm  P_ground  P_r20  (at tau)
//   uq_psi_l.bin   radial functions psi_l(r_i), l = 0..min(7, L-1), complex double, row-major [l][i] (for P_bound)
//   uq.log         grid and run parameters
#include <iostream>
#include <memory>
#include <complex>
#include <cmath>
#include <time.h>
typedef std::complex<double> cplxd;

#include <grid.h>
#include <hamop.h>
#include <wavefunction.h>
#include <parameter.hh>
#include <smallHelpers.hh>
#include <powers.hh>
#include <potentials_argon.hh>

using std::cout;
using std::endl;

int main(int argc, char **argv)
{
    clock_t t_clock = clock();
    grid g_prop, g_load;
    wavefunction staticpot, wf, wf_load;

    parameterListe para_ini("initial.param");
    parameterListe para("uq.param");

    // ground-state grid (from imag_prop)
    const long qprop_dim = 34;
    g_load.set_dim(qprop_dim);
    const double delta_r = para_ini.getDouble("delta-r");
    g_load.set_ngps(long(para_ini.getDouble("radial-grid-size") / delta_r), para_ini.getLong("ell-grid-size"), 1);
    g_load.set_delt(delta_r, 0.0, 0.0);
    g_load.set_offs(0, 0, 0);
    const int m_q = int(para_ini.getLong("initial-m"));   // m of the initial 3p orbital (conserved)
    const double nuclear_charge = para_ini.getDouble("nuclear-charge");
    const double Rco = para_ini.getDouble("pot-cutoff");

    // laser and numerics
    const double E0 = para.getDouble("E0");
    const double omega = para.getDouble("omega");
    const double ncyc = para.getDouble("n-cycles");
    const double r_abs = para.getDouble("r-abs");
    const double imag_width = para.getDouble("imag-width");
    const double imag_ampl = para.getDouble("imag-ampl");
    const long ell_size = para.getLong("ell-grid-size");
    const double dt_req = para.getDouble("delta-t");
    const long spc = para.getLong("samples-per-cycle");
    vecpot_uq A(E0, omega, ncyc);
    const double tau = A.get_duration();
    const double T = 2.0 * M_PI / omega;
    long k = long(floor(T / double(spc) / dt_req));
    if (k < 1) k = 1;
    long nblocks = long(ceil(tau / (dt_req * double(k))));
    const long nsteps = nblocks * k;
    const double dt = tau / double(nsteps);

    // propagation grid: absorber from r_abs to r_abs + imag_width
    g_prop.set_dim(qprop_dim);
    const long ngps_x = long((r_abs + imag_width) / delta_r);
    g_prop.set_ngps(ngps_x, ell_size, 1);
    g_prop.set_delt(delta_r);
    g_prop.set_offs(0, 0, 0);

    imagpot imaginarypot(long(imag_width / delta_r), imag_ampl);
    scalarpot scalarpotx(nuclear_charge, Rco);
    hamop hamilton;
    hamilton.init(g_prop, always_zero2, always_zero2, A, scalarpotx, always_zero5, always_zero5, imaginarypot, always_zero2);
    staticpot.init(g_prop.size());
    staticpot.calculate_staticpot(g_prop, hamilton);

    wf.init(g_prop.size());
    wf_load.init(g_load.size());
    string fname_ini = para.getString("init-wf-filename");
    FILE *file_wf_ini = fopen_with_check(fname_ini, "r");
    wf_load.init(g_load, file_wf_ini, 0, 0);
    wf.regrid(g_prop, g_load, wf_load);
    fclose(file_wf_ini);

    FILE *flog = fopen_with_check(string("./dat/uq.log"), "w");
    fprintf(flog, "qprop 3.2 real_prop_uq\nE0 %.12e omega %.12e n_cycles %g tau %.12e\n", E0, omega, ncyc, tau);
    fprintf(flog, "delta_r %.6e ngps_x %ld r_max %.6e ell_grid_size %ld r_abs %.6e imag_width %.6e imag_ampl %.6e\n",
            delta_r, ngps_x, delta_r * ngps_x, ell_size, r_abs, imag_width, imag_ampl);
    fprintf(flog, "dt_requested %.6e dt %.12e nsteps %ld stride %ld samples %ld samples_per_cycle %.3f\n",
            dt_req, dt, nsteps, k, nblocks + 1, T / (k * dt));
    fprintf(flog, "initial norm %.15e\n", wf.norm(g_prop));
    fclose(flog);

    FILE *fobs = fopen_with_check(string("./dat/uq_obser.dat"), "w");
    int me = 0;
    cplxd timestep = cplxd(dt, 0.0);
    auto sample = [&](double time) {
        cplxd P = wf.project(g_prop, g_load, wf_load, 0);
        double N = wf.norm(g_prop);
        double z = real(wf.expect_z(g_prop, m_q));
        double a_q = real(wf.accel_z(g_prop, m_q, hamilton, time, me, dt));
        double dAdt = (A(time + 0.5 * dt, me) - A(time - 0.5 * dt, me)) / dt;   // the term accel_z subtracts
        fprintf(fobs, "%.17e %.17e %.17e %.17e %.17e %.17e %.17e\n", time, z, a_q, a_q + dAdt, A.field(time),
                real(conj(P) * P), N);
    };
    for (long ts = 0; ts < nsteps; ts++)
    {
        const double time = dt * double(ts);
        if (ts % k == 0) sample(time);
        wf.propagate(timestep, time, g_prop, hamilton, me, staticpot, m_q, nuclear_charge);
        if (ts % (k * 400) == 0)
        {
            cout << "step " << ts << " of " << nsteps << endl;
            fflush(fobs);
        }
    }
    sample(tau);
    fclose(fobs);

    // final observables
    cplxd P = wf.project(g_prop, g_load, wf_load, 0);
    double N = wf.norm(g_prop);
    double p_r20 = 0.0;
    for (long ix = 0; ix < g_prop.ngps_x(); ix++)
    {
        if (g_prop.r(ix) >= 20.0) break;
        for (long l = 0; l < g_prop.ngps_y(); l++)
        {
            long idx = g_prop.index(ix, l, 0);
            p_r20 += real(conj(wf[idx]) * wf[idx]) * g_prop.delt_x();
        }
    }
    FILE *ffin = fopen_with_check(string("./dat/uq_final.dat"), "w");
    fprintf(ffin, "%.17e %.17e %.17e\n", N, real(conj(P) * P), p_r20);
    fclose(ffin);
    long lkeep = (g_prop.ngps_y() < 8) ? g_prop.ngps_y() : 8;
    FILE *fpsi = fopen_with_check(string("./dat/uq_psi_l.bin"), "wb");
    for (long l = 0; l < lkeep; l++)
        for (long ix = 0; ix < g_prop.ngps_x(); ix++)
        {
            cplxd v = wf[g_prop.index(ix, l, 0)];
            double re = real(v), im = imag(v);
            fwrite(&re, sizeof(double), 1, fpsi);
            fwrite(&im, sizeof(double), 1, fpsi);
        }
    fclose(fpsi);
    float sec = ((float)(clock() - t_clock)) / CLOCKS_PER_SEC;
    cout << "done: norm " << N << " P_ground " << real(conj(P) * P) << " P_r20 " << p_r20 << " cpu_s " << sec << endl;
    return 0;
}
