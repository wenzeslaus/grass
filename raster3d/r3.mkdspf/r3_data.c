#include "vizual.h"
#include <grass/raster3d.h>

/* Read one level of the current region. */
int r3read_level(void *g3map, RASTER3D_Region *g3reg G_UNUSED,
                 file_info *Headfax, float *data, int n_lev)
{
    Rast3d_get_block_window(g3map, 0, 0, n_lev, Headfax->xdim, Headfax->ydim, 1,
                            data, FCELL_TYPE);

    return 0;
}
