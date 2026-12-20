// ultrafastQ round-4 task B2: potentials for 3D argon (SAE) with the library's pulse.
// Vector potential: A(t) = -int_0^t E dt', E(t) = E0 sin^2(pi t/tau) cos(omega t) on [0, tau], closed form identical
// to common/uq_bridge.vector_potential (A(tau) = 0 for an integer number of cycles); A = 0 outside [0, tau].

double always_zero2(double t, int me) { return 0; };
double always_zero5(double x, double y, double z, double t, int me) { return 0; };

class vecpot_uq
{
    double E0, omega, tau, w1;
public:
    vecpot_uq(double E0_, double omega_, double ncyc) : E0(E0_), omega(omega_)
    {
        tau = ncyc * 2.0 * M_PI / omega;
        w1 = 2.0 * M_PI / tau;
    };
    double operator()(double time, int me) const
    {
        if (E0 == 0.0) return 0.0;
        double t = (time < 0.0) ? 0.0 : ((time > tau) ? tau : time);
        double integral = 0.5 * sin(omega * t) / omega
                          - 0.25 * (sin((omega + w1) * t) / (omega + w1) + sin((omega - w1) * t) / (omega - w1));
        return -E0 * integral;
    };
    double field(double time) const   // E(t) of the library pulse
    {
        if (time < 0.0 || time > tau) return 0.0;
        double s = sin(M_PI * time / tau);
        return E0 * s * s * cos(omega * time);
    };
    double get_duration() const { return tau; };
};

// Argon in the single-active-electron approximation (3p valence electron).  ARGON_POT selects the model potential:
//   1 = Muller, Phys. Rev. A 60, 1341 (1999):  V(r) = -[1 + 5.4 exp(-r) + 11.6 exp(-3.682 r)] / r
//   2 = Tong & Lin, J. Phys. B 38, 2593 (2005): V(r) = -[1 + 16.039 exp(-2.007 r) - 25.543 r exp(-4.525 r)
//                                                        + 0.961 exp(-0.443 r)] / r
// Both tend to -18/r at the nucleus and to -1/r far away.  The acceptance test (accept_argon.py) requires the 3p
// energy of Qprop's own discretisation to be -0.5792 a.u. (15.76 eV) within 0.002 before any production run.
// nuclear-charge in initial.param is 18 (the charge seen at the origin, used by Qprop's l = 0 corner correction);
// the potential below does not scale with it.
#ifndef ARGON_POT
#define ARGON_POT 1
#endif
class scalarpot
{
    double nuclear_charge;
    double R_co;
public:
    scalarpot(double charge, double co) : nuclear_charge(charge), R_co(co) {};
    double v(double r) const
    {
#if ARGON_POT == 1
        return -(1.0 + 5.4 * exp(-r) + 11.6 * exp(-3.682 * r)) / r;
#else
        return -(1.0 + 16.039 * exp(-2.007 * r) - 25.543 * r * exp(-4.525 * r) + 0.961 * exp(-0.443 * r)) / r;
#endif
    };
    double operator()(double x, double y, double z, double time, int me) const
    {
        // x is the radial coordinate in Qprop's linear (34) geometry, as in the hydrogen scalarpot
        if (x < R_co) return v(x);
        const double m = 1.0 / pow2(R_co);
        return (x < 2 * R_co) ? -1.0 / R_co + m * (x - R_co) : 0.0;
    };
    double get_nuclear_charge() { return nuclear_charge; };
};

// Qprop's imaginary absorber: ampl * ((i - i_start)/width)^16 over the last `width` grid points
class imagpot
{
    long imag_potential_width;
    double ampl_im;
public:
    imagpot(long width, double ampl = 100.0) : ampl_im(ampl), imag_potential_width(width) {};
    double operator()(long xindex, long yindex, long zindex, double time, grid g)
    {
        if (ampl_im > 1.0)
        {
            const long imag_start = g.ngps_x() - imag_potential_width;
            if (xindex < imag_start) return 0;
            const double r = double(xindex - imag_start) / double(imag_potential_width);
            return ampl_im * pow2(pow2(pow2(pow2(r))));
        }
        return 0.0;
    };
};
