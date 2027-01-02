/*****************************************************************************
 *
 * MODULE:       GRASS 3D raster library
 *
 * PURPOSE:      Unit tests of using different open maps in different threads
 *
 * SPDX-FileCopyrightText: 2026 GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 *****************************************************************************/

#include <stdio.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <grass/raster.h>

#include "test_raster3d_lib.h"

#define COLS    50
#define ROWS    40
#define DEPTHS  15

#define N_MAPS  5

/* Each map is open three times when it is read. */
#define N_READS (3 * N_MAPS)

/* Fewer tiles than in a row, so tiles are read again for each row, and tiles
 * which are not complete are moved to and from a temporary file. */
#define CACHE   2

struct map_type {
    int file_type;
    /* Type of the tiles in memory when the map is written */
    int tile_type;
    int compression;
    int tile_x, tile_y, tile_z;
};

/* Maps which differ in the size of the buffers for a tile and in the
 * conversion between the tiles in memory and in the file. The first and the
 * last one are the same, so that a buffer with the right size and the values of
 * another map is tested, too. */
static const struct map_type map_types[N_MAPS] = {
    {FCELL_TYPE, FCELL_TYPE, RASTER3D_COMPRESSION, 8, 8, 8},
    {FCELL_TYPE, DCELL_TYPE, RASTER3D_COMPRESSION, 7, 9, 4},
    {DCELL_TYPE, DCELL_TYPE, RASTER3D_COMPRESSION, 16, 10, 5},
    {DCELL_TYPE, DCELL_TYPE, RASTER3D_NO_COMPRESSION, 10, 8, 5},
    {FCELL_TYPE, FCELL_TYPE, RASTER3D_COMPRESSION, 8, 8, 8}};

/* The value depends on the map. Most of the values are thirds, which differ
 * between float and double. */
static double cell_value(int map_index, int x, int y, int z)
{
    double value;

    if ((x + y + z + map_index) % 7 == 0)
        Rast_set_d_null_value(&value, 1);
    else
        value = (x + 100.0 * y + 10000.0 * z + 1000000.0 * map_index) / 3;
    return value;
}

static void get_name(int map_index, char *name)
{
    snprintf(name, GNAME_MAX, "test_threads_%d", map_index);
}

static RASTER3D_Map *open_new_map(int map_index)
{
    const struct map_type *map_type = &map_types[map_index];
    char name[GNAME_MAX];
    RASTER3D_Region region;
    RASTER3D_Map *map;

    /* Projection and zone need to agree with the project. */
    Rast3d_get_window(&region);
    region.north = ROWS;
    region.south = 0;
    region.east = COLS;
    region.west = 0;
    region.top = DEPTHS;
    region.bottom = 0;
    region.rows = ROWS;
    region.cols = COLS;
    region.depths = DEPTHS;
    Rast3d_adjust_region(&region);

    get_name(map_index, name);
    map = Rast3d_open_new_param(name, map_type->tile_type, CACHE, &region,
                                map_type->file_type, map_type->compression,
                                RASTER3D_MAX_PRECISION, map_type->tile_x,
                                map_type->tile_y, map_type->tile_z);
    if (map == NULL)
        G_fatal_error("Unable to create <%s>", name);
    return map;
}

static RASTER3D_Map *open_old_map(int map_index, int tile_type, int cache)
{
    char name[GNAME_MAX];
    RASTER3D_Map *map;

    get_name(map_index, name);
    map = Rast3d_open_cell_old(name, G_mapset(), RASTER3D_DEFAULT_WINDOW,
                               tile_type, cache);
    if (map == NULL)
        G_fatal_error("Unable to open <%s>", name);
    return map;
}

/* Write all cells and tiles. Return the number of errors. */
static int write_cells(RASTER3D_Map *map, int map_index)
{
    int x, y, z;
    int errors = 0;

    for (z = 0; z < DEPTHS; z++)
        for (y = 0; y < ROWS; y++)
            for (x = 0; x < COLS; x++)
                errors += !Rast3d_put_double(map, x, y, z,
                                             cell_value(map_index, x, y, z));
    errors += !Rast3d_flush_all_tiles(map);
    return errors;
}

/* Compare all cells with the values which were written. Return the number of
 * errors. */
static int check_cells(RASTER3D_Map *map, int map_index, int tile_type)
{
    int x, y, z;
    int errors = 0;
    const struct map_type *map_type = &map_types[map_index];
    int is_float = map_type->file_type == FCELL_TYPE || tile_type == FCELL_TYPE;

    for (z = 0; z < DEPTHS; z++)
        for (y = 0; y < ROWS; y++)
            for (x = 0; x < COLS; x++) {
                double value = Rast3d_get_double_region(map, x, y, z);
                double expected = cell_value(map_index, x, y, z);

                if (Rast_is_d_null_value(&expected))
                    errors += !Rast_is_d_null_value(&value);
                else
                    errors += value != (is_float ? (float)expected : expected);
            }
    return errors;
}

/* Write all maps at the same time, one in each thread. */
static int test_write(void)
{
    int i;
    int errors = 0;
    RASTER3D_Map *maps[N_MAPS];

    for (i = 0; i < N_MAPS; i++)
        maps[i] = open_new_map(i);

#pragma omp parallel for num_threads(N_MAPS) schedule(static, 1) \
    reduction(+ : errors)
    for (i = 0; i < N_MAPS; i++)
        errors += write_cells(maps[i], i);

    for (i = 0; i < N_MAPS; i++)
        if (!Rast3d_close(maps[i]))
            G_fatal_error("Unable to close a new map");
    if (errors)
        G_message("%d errors when writing", errors);

    /* The values are checked without threads. */
    for (i = 0; i < N_MAPS; i++) {
        RASTER3D_Map *map = open_old_map(i, RASTER3D_TILE_SAME_AS_FILE, CACHE);
        int map_errors = check_cells(map, i, map_types[i].file_type);

        if (map_errors)
            G_message("%d errors in map %d", map_errors, i);
        errors += map_errors;
        Rast3d_close(map);
    }
    return errors;
}

/* Read all maps at the same time, each in three threads, with tiles in memory
 * of a different type in one of them and without a cache in another one. */
static int test_read(void)
{
    int i;
    int errors = 0;
    int n_threads = 1;
    RASTER3D_Map *maps[N_READS];
    int tile_types[N_READS];

    for (i = 0; i < N_READS; i++) {
        tile_types[i] = i % 3 ? DCELL_TYPE : FCELL_TYPE;
        maps[i] = open_old_map(i / 3, tile_types[i],
                               i % 3 == 2 ? RASTER3D_NO_CACHE : CACHE);
    }

#pragma omp parallel for num_threads(N_READS) schedule(static, 1) \
    reduction(+ : errors)
    for (i = 0; i < N_READS; i++) {
#if defined(_OPENMP)
        if (i == 0)
            n_threads = omp_get_num_threads();
#endif
        errors += check_cells(maps[i], i / 3, tile_types[i]);
    }

    for (i = 0; i < N_READS; i++)
        Rast3d_close(maps[i]);
    if (errors)
        G_message("%d errors when reading", errors);
    if (n_threads == 1)
        G_message("Only one thread was used, so threads were not tested");
    return errors;
}

int unit_test_threads(void)
{
    int i;
    int sum = 0;
    char name[GNAME_MAX];

    G_message("\n++ Running raster3d threads unit tests ++");

    sum += test_write();
    sum += test_read();

    for (i = 0; i < N_MAPS; i++) {
        get_name(i, name);
        G_remove("grid3", name);
    }

    if (sum > 0)
        G_warning("\n-- raster3d threads unit tests failure --");
    else
        G_message("\n-- raster3d threads unit tests finished successfully --");

    /* The sum can be a multiple of 256, which would be a zero exit code. */
    return sum > 0;
}
