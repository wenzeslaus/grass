MODULE_TOPDIR = ../..

PGM=v.out.pdal

LIBES = $(RASTERLIB) $(GPROJLIB) $(VECTORLIB) $(DBMILIB) $(GISLIB) $(MATHLIB) $(PDALLIBS)
DEPENDENCIES = $(RASTERDEP) $(GPROJDEP) $(VECTORDEP) $(DBMIDEP) $(GISDEP)

EXTRA_INC = $(VECT_INC) $(PROJINC) $(PDALINC)
EXTRA_CFLAGS = $(VECT_CFLAGS)

include $(MODULE_TOPDIR)/include/Make/Module.make

LINK = $(CXX)

ifneq ($(strip $(CXX)),)
ifneq ($(USE_PDAL),)
default: cmd
endif
endif
