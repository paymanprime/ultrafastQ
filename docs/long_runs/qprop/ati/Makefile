# ATI (task 3) on Qprop 3.2: excited-example programs with the library pulse (potentials_ati.hh)
QP = ../qprop_v3.2
CXXFLAGS = -O3 -ffast-math -march=x86-64-v3 -std=c++11 -I. -I$(QP)/src/base
LIBS = -L$(QP)/lib/x86_64 -lqprop -lgsl -lgslcblas -lm
all: imag_prop real_prop isurfv tsurff
%: %.cc potentials_ati.hh
	g++ $(CXXFLAGS) $< -o $@ $(LIBS)
clean:
	rm -f imag_prop real_prop isurfv tsurff
