/*****************************************************************************
 *
 * MODULE:       GRASS 3D raster library
 *
 * PURPOSE:      Unit tests of reading blocks of cells
 *
 * SPDX-FileCopyrightText: 2026 GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 *****************************************************************************/

#include <grass/raster.h>

#include "test_raster3d_lib.h"

#define COLS    10
#define ROWS    15
#define DEPTHS  5

/* The highest number of tiles in the maps */
#define N_TILES 24

/* A value which is not in the map */
#define MARKER  -5.0

#define NAME    "test_get_block"

struct map_type {
    int type;
    int tile_x, tile_y, tile_z;
};

/* The last tiles of the first map are only partly in the map. The tiles of the
 * second map end where the map ends. */
static const struct map_type map_types[] = {{FCELL_TYPE, 4, 4, 3},
                                            {DCELL_TYPE, 5, 5, 5}};

/* First cell and number of cells of a block in one dimension */
struct range {
    int start;
    int size;
};

#define N_RANGES 8

/* Fill the ranges for a dimension with the given number of cells in the map */
static void fill_ranges(struct range *ranges, int cells)
{
    const struct range values[N_RANGES] = {
        {1, 2},           /* inside of one tile */
        {2, 4},           /* in two tiles, the depths partly after the map */
        {0, cells},       /* whole map */
        {-2, 5},          /* partly before the map */
        {cells - 2, 7},   /* partly after the map */
        {-5, cells + 10}, /* larger than the map */
        {-6, 3},          /* before the map */
        {cells + 1, 4}    /* after the map */
    };
    int i;

    for (i = 0; i < N_RANGES; i++)
        ranges[i] = values[i];
}

static int is_masked_out(int x, int y, int z)
{
    return (x + 2 * y + 3 * z) % 5 == 0;
}

/* Most of the values are thirds, which differ between float and double.
 * Some cells and all cells outside of the map are null. */
static double cell_value(int x, int y, int z, int mask)
{
    double value;

    if (x < 0 || y < 0 || z < 0 || x >= COLS || y >= ROWS || z >= DEPTHS ||
        (x + y + z) % 7 == 0 || (mask && is_masked_out(x, y, z)))
        Rast_set_d_null_value(&value, 1);
    else
        value = (x + 100.0 * y + 10000.0 * z) / 3;
    return value;
}

static double mask_value(int x, int y, int z, int mask G_UNUSED)
{
    double value = 0;

    if (is_masked_out(x, y, z))
        Rast_set_d_null_value(&value, 1);
    return value;
}

static void fill_region(RASTER3D_Region *region)
{
    /* Projection and zone need to agree with the project. */
    Rast3d_get_window(region);
    region->north = ROWS;
    region->south = 0;
    region->east = COLS;
    region->west = 0;
    region->top = DEPTHS;
    region->bottom = 0;
    region->rows = ROWS;
    region->cols = COLS;
    region->depths = DEPTHS;
    Rast3d_adjust_region(region);
}

static void write_map(const char *name, const struct map_type *map_type,
                      double (*get_value)(int, int, int, int))
{
    int x, y, z;
    RASTER3D_Region region;
    RASTER3D_Map *map;

    fill_region(&region);
    map = Rast3d_open_new_param(name, map_type->type, N_TILES, &region,
                                map_type->type, RASTER3D_COMPRESSION,
                                RASTER3D_MAX_PRECISION, map_type->tile_x,
                                map_type->tile_y, map_type->tile_z);
    if (map == NULL)
        G_fatal_error("Unable to create <%s>", name);
    for (z = 0; z < DEPTHS; z++)
        for (y = 0; y < ROWS; y++)
            for (x = 0; x < COLS; x++)
                if (!Rast3d_put_double(map, x, y, z, get_value(x, y, z, 0)))
                    G_fatal_error("Unable to put a value");
    if (!Rast3d_close(map))
        G_fatal_error("Unable to close <%s>", name);
}

/* Read one block and compare it. Return the number of errors. */
static int check_block(RASTER3D_Map *map, int map_type, const struct range *xs,
                       const struct range *ys, const struct range *zs, int type,
                       int mask)
{
    int i, x, y, z;
    int errors = 0;
    int n = xs->size * ys->size * zs->size;
    int length = Rast3d_length(type);
    /* The first and the last value are not a part of the block. */
    void *buffer = G_malloc((size_t)(n + 2) * length);
    double marker = MARKER;

    for (i = 0; i < n + 2; i++)
        Rast3d_copy_values(&marker, 0, DCELL_TYPE, buffer, i, type, 1);

    Rast3d_get_block(map, xs->start, ys->start, zs->start, xs->size, ys->size,
                     zs->size, G_incr_void_ptr(buffer, length), type);

    i = 1;
    for (z = zs->start; z < zs->start + zs->size; z++)
        for (y = ys->start; y < ys->start + ys->size; y++)
            for (x = xs->start; x < xs->start + xs->size; x++, i++) {
                double value, expected = cell_value(x, y, z, mask);

                Rast3d_copy_values(buffer, i, type, &value, 0, DCELL_TYPE, 1);
                if (Rast_is_d_null_value(&expected)) {
                    errors += !Rast_is_d_null_value(&value);
                    continue;
                }
                if (map_type == FCELL_TYPE || type == FCELL_TYPE)
                    expected = (float)expected;
                errors += value != expected;
            }
    for (i = 0; i < n + 2; i += n + 1) {
        double value;

        Rast3d_copy_values(buffer, i, type, &value, 0, DCELL_TYPE, 1);
        errors += value != MARKER;
    }
    G_free(buffer);
    if (errors)
        G_message("%d errors in block at %d %d %d with %d x %d x %d cells",
                  errors, xs->start, ys->start, zs->start, xs->size, ys->size,
                  zs->size);
    return errors;
}

static int test_blocks(int map_type, int cache, int mask)
{
    int x, y, z;
    int errors = 0;
    struct range xs[N_RANGES], ys[N_RANGES], zs[N_RANGES];
    RASTER3D_Region region;
    RASTER3D_Map *map;

    fill_region(&region);
    map = Rast3d_open_cell_old(NAME, G_mapset(), &region,
                               RASTER3D_TILE_SAME_AS_FILE, cache);
    if (map == NULL)
        G_fatal_error("Unable to open <%s>", NAME);
    if (mask)
        Rast3d_mask_on(map);

    fill_ranges(xs, COLS);
    fill_ranges(ys, ROWS);
    fill_ranges(zs, DEPTHS);
    for (z = 0; z < N_RANGES; z++)
        for (y = 0; y < N_RANGES; y++)
            for (x = 0; x < N_RANGES; x++) {
                errors += check_block(map, map_type, &xs[x], &ys[y], &zs[z],
                                      FCELL_TYPE, mask);
                errors += check_block(map, map_type, &xs[x], &ys[y], &zs[z],
                                      DCELL_TYPE, mask);
            }

    if (!Rast3d_close(map))
        G_fatal_error("Unable to close <%s>", NAME);
    if (errors)
        G_message("%d errors with %s map, %d tiles in cache%s", errors,
                  map_type == DCELL_TYPE ? "DCELL" : "FCELL", cache,
                  mask ? ", and mask" : "");
    return errors;
}

int unit_test_get_block(void)
{
    static const int caches[] = {RASTER3D_NO_CACHE, 1, 2, N_TILES};
    size_t i, j;
    int sum = 0;

    G_message("\n++ Running raster3d get block unit tests ++");

    if (Rast3d_mask_file_exists())
        G_fatal_error("The test needs a mapset without a 3D raster mask");

    write_map(Rast3d_mask_file(), &map_types[0], mask_value);
    if (!Rast3d_mask_open_old())
        G_fatal_error("Unable to open the 3D raster mask");
    for (i = 0; i < sizeof(map_types) / sizeof(map_types[0]); i++) {
        write_map(NAME, &map_types[i], cell_value);
        for (j = 0; j < sizeof(caches) / sizeof(caches[0]); j++) {
            sum += test_blocks(map_types[i].type, caches[j], FALSE);
            sum += test_blocks(map_types[i].type, caches[j], TRUE);
        }
    }
    Rast3d_mask_close();
    G_remove("grid3", Rast3d_mask_file());
    G_remove("grid3", NAME);

    if (sum > 0)
        G_warning("\n-- raster3d get block unit tests failure --");
    else
        G_message(
            "\n-- raster3d get block unit tests finished successfully --");

    /* The sum can be a multiple of 256, which would be a zero exit code. */
    return sum > 0;
}
