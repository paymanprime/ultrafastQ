// ultrafastQ cluster task 3/4: potentials for 3D hydrogen with the library's pulse.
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

// Pure Coulomb -Z/r (pot-cutoff far outside the box keeps Qprop's example form unchanged inside it)
class scalarpot
{
    double nuclear_charge;
    double R_co;
public:
    scalarpot(double charge, double co) : nuclear_charge(charge), R_co(co) {};
    double operator()(double x, double y, double z, double time, int me) const
    {
        const double m = 1.0 / pow2(R_co);
        double result = (x < R_co) ? -1.0 / x : ((x < 2 * R_co) ? -1.0 / R_co + m * (x - R_co) : 0.0);
        return nuclear_charge * result;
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
