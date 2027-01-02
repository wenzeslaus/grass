MODULE_TOPDIR = ../..

LIB = RASTER3D

include $(MODULE_TOPDIR)/include/Make/Lib.make
include $(MODULE_TOPDIR)/include/Make/Doxygen.make

LIBES = $(OPENMP_LIBPATH) $(OPENMP_LIB)
EXTRA_INC = $(OPENMP_INCPATH)
EXTRA_CFLAGS = $(OPENMP_CFLAGS)

default: lib

#doxygen:
DOXNAME=raster3d
