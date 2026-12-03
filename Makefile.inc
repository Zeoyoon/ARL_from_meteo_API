# Local build configuration for the copied HYSPLIT data2arl sources.
PREFIX=$(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../.eccodes)
FC=$(PREFIX)/bin/x86_64-conda-linux-gnu-gfortran
AR=ar
FFLAGS=-O2 -fconvert=big-endian -frecord-marker=4 -finit-local-zero -fallow-argument-mismatch -Wno-error
FFLAGS_FREEFORM=-ffree-form
NETINC=-I$(PREFIX)/include
NETLIBS=-L$(PREFIX)/lib -Wl,-rpath,$(PREFIX)/lib -lnetcdff -lnetcdf
ECCODES_TOPDIR=$(PREFIX)
ECCODESINC=-I$(PREFIX)/include
ECCODESLIBS=-L$(PREFIX)/lib -Wl,-rpath,$(PREFIX)/lib -leccodes_f90 -leccodes
