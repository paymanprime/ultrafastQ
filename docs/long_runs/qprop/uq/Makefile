# ultrafastQ driver on Qprop 3.2 (library built in ../qprop_v3.2/src/base with -march=x86-64-v3)
QP = ../qprop_v3.2
CXXFLAGS = -O3 -ffast-math -march=x86-64-v3 -std=c++11 -I. -I$(QP)/src/base
LIBS = -L$(QP)/lib/x86_64 -lqprop -lm
all: imag_prop real_prop_uq
imag_prop: imag_prop.cc potentials_uq.hh
	g++ $(CXXFLAGS) imag_prop.cc -o $@ $(LIBS)
real_prop_uq: real_prop_uq.cc potentials_uq.hh
	g++ $(CXXFLAGS) real_prop_uq.cc -o $@ $(LIBS)
clean:
	rm -f imag_prop real_prop_uq
