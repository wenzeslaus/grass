#include "vizual.h"
#include <grass/raster3d.h>

/* Read one level of the current region. */
int r3read_level(void *g3map, RASTER3D_Region *g3reg G_UNUSED,
                 file_info *Headfax, float *data, int n_lev)
{
    int x, y;

    for (y = 0; y < Headfax->ydim; y++)
        for (x = 0; x < Headfax->xdim; x++)
            *data++ = Rast3d_get_float(g3map, x, y, n_lev);

    return 0;
}
