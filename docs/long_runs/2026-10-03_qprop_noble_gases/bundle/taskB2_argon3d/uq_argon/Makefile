# ultrafastQ round-4 task B2: argon drivers on Qprop 3.2 (copy this folder to ~/cluster_bundle_v2_38/tdse/qprop/uq_argon)
QP = ../qprop_v3.2
CXXFLAGS = -O3 -ffast-math -march=x86-64-v3 -std=c++11 -I. -I$(QP)/src/base
LIBS = -L$(QP)/lib/x86_64 -lqprop -lm
all: imag_prop_muller real_prop_argon_muller imag_prop_tonglin real_prop_argon_tonglin
imag_prop_muller: imag_prop.cc potentials_argon.hh
	g++ $(CXXFLAGS) -DARGON_POT=1 imag_prop.cc -o $@ $(LIBS)
real_prop_argon_muller: real_prop_argon.cc potentials_argon.hh
	g++ $(CXXFLAGS) -DARGON_POT=1 real_prop_argon.cc -o $@ $(LIBS)
imag_prop_tonglin: imag_prop.cc potentials_argon.hh
	g++ $(CXXFLAGS) -DARGON_POT=2 imag_prop.cc -o $@ $(LIBS)
real_prop_argon_tonglin: real_prop_argon.cc potentials_argon.hh
	g++ $(CXXFLAGS) -DARGON_POT=2 real_prop_argon.cc -o $@ $(LIBS)
clean:
	rm -f imag_prop_muller real_prop_argon_muller imag_prop_tonglin real_prop_argon_tonglin
