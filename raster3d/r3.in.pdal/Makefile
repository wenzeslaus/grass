MODULE_TOPDIR = ../..

PGM = r3.in.pdal

LIBES = $(RASTER3DLIB) $(RASTERLIB) $(SEGMENTLIB) $(GPROJLIB) $(GISLIB) $(MATHLIB) $(PDALLIBS)
DEPENDENCIES = $(RASTER3DDEP) $(RASTERDEP) $(SEGMENTDEP) $(GPROJDEP) $(GISDEP)

EXTRA_INC = $(PROJINC) $(GDALCFLAGS) $(PDALINC)

include $(MODULE_TOPDIR)/include/Make/Module.make

LINK = $(CXX)

ifneq ($(strip $(CXX)),)
ifneq ($(USE_PDAL),)
default: cmd
endif
endif
