MODULE_TOPDIR = ../..

PGM = m.pdal.info

LIBES = $(GPROJLIB) $(GISLIB) $(PARSONLIB) $(PDALLIBS) $(GDALLIBS)
DEPENDENCIES = $(GPROJDEP) $(GISDEP)

EXTRA_INC = $(PROJINC) $(PDALINC) $(GDALCFLAGS)

include $(MODULE_TOPDIR)/include/Make/Module.make

LINK = $(CXX)

ifneq ($(strip $(CXX)),)
ifneq ($(USE_PDAL),)
default: cmd
endif
endif
