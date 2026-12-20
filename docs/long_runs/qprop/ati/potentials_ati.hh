// Definitions of potentials

double always_zero2(double t, int me) {
    return 0;
};

double always_zero5(double x, double y, double z, double t, int me) {
    return 0;
};

// The library pulse (ultrafastQ 2.4.19, common/uq_bridge.py): E(t) = E0 sin^2(pi t/tau) cos(omega t) on [0, tau],
// A(t) = -int_0^t E in closed form (A(tau) = 0), alpha(t) = int_0^t A in closed form; zero field outside [0, tau].
// Keeps the example's constructor: pulse 1 (omega-1, num-cycles-1, max-electric-field-1-x) is the library pulse;
// pulse 2 must be off (E_max2 = 0), CEP and delay are not used.
class vecpot
{
    double omega, E0, n_c, tau, w1;
public:
    vecpot(double om1, double om2, double n_cyc1, double n_cyc2, double delay, double E_max1, double E_max2, double cep1, double cep2)
        : omega(om1), E0(E_max1), n_c(n_cyc1)
    {
        tau = (n_c > 0.0) ? n_c * 2.0 * M_PI / omega : 0.0;
        w1 = (tau > 0.0) ? 2.0 * M_PI / tau : 0.0;
        if (E_max2 != 0.0) { fprintf(stderr, "potentials_ati.hh: second pulse not supported\n"); exit(1); }
    };
    double operator()(double time, int me) const
    {
        if (E0 == 0.0 || tau == 0.0) return 0.0;
        double t = (time < 0.0) ? 0.0 : ((time > tau) ? tau : time);
        return -E0 * (0.5 * sin(omega * t) / omega
                      - 0.25 * (sin((omega + w1) * t) / (omega + w1) + sin((omega - w1) * t) / (omega - w1)));
    };
    double get_duration() { return tau; };
    double get_Up() { return 0.25 * E0 * E0 / (omega * omega); };
    double integral(double Time)
    {
        if (E0 == 0.0 || tau == 0.0) return 0.0;
        double t = (Time < 0.0) ? 0.0 : ((Time > tau) ? tau : Time);
        const double a = omega + w1, b = omega - w1;
        return -E0 * (0.5 * (1.0 - cos(omega * t)) / (omega * omega)
                      - 0.25 * ((1.0 - cos(a * t)) / (a * a) + (1.0 - cos(b * t)) / (b * b)));
    };
};

class scalarpot 
{
  double nuclear_charge;
  double R_co;
public:
  scalarpot(double charge, double co) : nuclear_charge(charge), R_co(co) {
    //
  };
  double operator()(double x, double y, double z, double time, int me) const {
    // Scrinzi potential
    // double result=(x<R_co)?nuclear_charge*(-1.0/x-pow2(x)/(2*pow3(R_co))+3.0/(2.0*R_co)):0.0;
    // Simple Volker potential; first -1/r then linear then zero
    const double m=1.0/pow2(R_co);
    double result=(x<R_co)?-1.0/x:((x<2*R_co)?-1.0/R_co+m*(x-R_co):0.0);
    return nuclear_charge*result;
  };
  double get_nuclear_charge() {return nuclear_charge; };
};

class imagpot {
  long imag_potential_width;
  double ampl_im;  // Amplitude of imaginary absorbing potential  <--------------  100.0 imag pot on,  0.0 off
public:
  imagpot(long width, double ampl=100.0) : ampl_im(ampl), imag_potential_width(width) {
    //
  };
  double operator()(long xindex, long yindex, long zindex, double time, grid g) {
    if (ampl_im>1.0) {
      const long imag_start=g.ngps_x()-imag_potential_width;
      if (xindex<imag_start)
	return 0;
      else {
	const double r=double(xindex-imag_start)/double(imag_potential_width);
	return ampl_im*pow2(pow2(pow2(pow2(r))));
      };
    }
    else {
      return 0.0;
    };
  };
};
