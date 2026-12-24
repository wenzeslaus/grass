/*
 * r3.in.v5d - program for data conversion from the V5D format
 * of the VIS5D visualization software to 3D raster GRASS
 * data format.
 *
 * Copyright Jaroslav Hofierka
 * GeoModel,s.r.o., Bratislava, Slovakia 2000
 *
 * Comments or bug reports please send to hofierka@geomodel.sk
 *
 * This program is free software; you can redistribute it and/or
 * modify it under the terms of the GNU General Public License
 * as published by the Free Software Foundation; either version 2
 * of the License, or (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#include <grass/config.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "binio.h"
#include "v5d.h"
#include <grass/gis.h>
#include <grass/raster3d.h>
#include <grass/glocale.h>

/*---------------------------------------------------------------------------*/

void *map = NULL;

/*---------------------------------------------------------------------------*/
static void fatalError(char *errorMsg)
{
    if (map != NULL) {
        /* should unopen map here! */
    }

    Rast3d_fatal_error("%s", errorMsg);
}

/*---------------------------------------------------------------------------*/

typedef struct {
    struct Option *input, *output, *nv;
} paramType;

static paramType param;

static void setParams(void)
{
    param.input = G_define_standard_option(G_OPT_F_INPUT);
    param.input->description = _("Name of V5D raster file to be imported");

    param.output = G_define_standard_option(G_OPT_R3_OUTPUT);

    param.nv = G_define_standard_option(G_OPT_M_NULL_VALUE);
    param.nv->answer = "none";
}

/*---------------------------------------------------------------------------*/

static void getParams(char **input, char **output, int *convertNull,
                      double *nullValue)
{
    *input = param.input->answer;
    *output = param.output->answer;
    *convertNull = (strcmp(param.nv->answer, "none") != 0);
    if (*convertNull)
        if (sscanf(param.nv->answer, "%lf", nullValue) != 1)
            fatalError("getParams: NULL-value value invalid");
}

/*---------------------------------------------------------------------------*/

/* Set the region to the grid of the first variable in the file */
static void get_region(v5dstruct *v5d, RASTER3D_Region *region)
{
    /* r3.out.v5d -m writes a negative increment between columns. */
    double res_r = fabs(v5d->ProjArgs[2]);
    double res_c = fabs(v5d->ProjArgs[3]);
    double res_l = fabs(v5d->VertArgs[1]);

    if (v5d->VerticalSystem > 1)
        G_fatal_error(
            _("V5D files with unequally spaced levels are not supported"));
    if (res_r == 0 || res_c == 0 || res_l == 0)
        G_fatal_error(_("Resolution in the V5D file is zero"));

    region->rows = v5d->Nr;
    region->cols = v5d->Nc;
    region->depths = v5d->Nl[0];
    region->north = v5d->ProjArgs[0];
    region->south = region->north - region->rows * res_r;
    region->west = v5d->ProjArgs[1];
    region->east = region->west + region->cols * res_c;
    region->bottom = v5d->VertArgs[0];
    region->top = region->bottom + region->depths * res_l;
    Rast3d_adjust_region(region);
}

/*---------------------------------------------------------------------------*/

/* Write the first variable in the first time step to the 3D raster map */
static void convert(v5dstruct *v5d, RASTER3D_Region *region, int convertNull)
{
    int x, y, z;
    size_t cnt = 0;
    float value;
    float *data = G_malloc((size_t)region->rows * region->cols *
                           region->depths * sizeof(float));

    if (!v5dReadGrid(v5d, 0, 0, data))
        G_fatal_error(_("Unable to read grid from V5D file"));

    /* In the file, rows change fastest, from north to south */
    for (z = 0; z < region->depths; z++) {
        for (x = 0; x < region->cols; x++) {
            for (y = 0; y < region->rows; y++) {
                value = data[cnt++];
                if (convertNull && IS_MISSING(value))
                    Rast3d_set_null_value(&value, 1, FCELL_TYPE);
                Rast3d_put_float(map, x, y, z, value);
            }
        }
    }

    G_free(data);
}

/*---------------------------------------------------------------------------*/

int main(int argc, char *argv[])
{
    char *input, *output;
    int convertNull;
    double nullValue;
    int useTypeDefault, type, useCompressionDefault, doCompression;
    int usePrecisionDefault, precision, useDimensionDefault, tileX, tileY,
        tileZ;
    RASTER3D_Region region;
    struct GModule *module;
    v5dstruct v5d;

    map = NULL;

    G_gisinit(argv[0]);
    module = G_define_module();
    G_add_keyword(_("raster3d"));
    G_add_keyword(_("import"));
    G_add_keyword(_("voxel"));
    module->description = _("Import 3-dimensional Vis5D files.");

    setParams();
    Rast3d_set_standard3d_input_params();

    if (G_parser(argc, argv))
        exit(1);

    getParams(&input, &output, &convertNull, &nullValue);
    if (!Rast3d_get_standard3d_params(
            &useTypeDefault, &type, &useCompressionDefault, &doCompression,
            &usePrecisionDefault, &precision, &useDimensionDefault, &tileX,
            &tileY, &tileZ))
        fatalError("main: error getting standard parameters");

    if (!v5dOpenFile(input, &v5d))
        G_fatal_error(_("Unable to open V5D file <%s>"), input);

    Rast3d_get_window(&region);
    get_region(&v5d, &region);

    map = Rast3d_open_new_param(output, RASTER3D_TILE_SAME_AS_FILE,
                                RASTER3D_USE_CACHE_XY, &region, type,
                                doCompression, precision, tileX, tileY, tileZ);
    if (map == NULL)
        fatalError(_("Unable to open 3D raster map"));

    convert(&v5d, &region, convertNull);
    v5dCloseFile(&v5d);

    if (!Rast3d_close(map))
        fatalError(_("Unable to close 3D raster map"));
    map = NULL;

    return 0;
}

/*---------------------------------------------------------------------------*/
