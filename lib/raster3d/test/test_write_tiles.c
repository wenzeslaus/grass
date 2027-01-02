/*****************************************************************************
 *
 * MODULE:       GRASS 3D raster library
 *
 * PURPOSE:      Unit tests of writing tiles to the file of a map
 *
 * SPDX-FileCopyrightText: 2027 GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 *****************************************************************************/

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef _WIN32
#include <signal.h>
#include <sys/resource.h>
#include <sys/stat.h>
#endif

#include <grass/raster.h>

#include "test_raster3d_lib.h"

#define NAME   "test_write_tiles"

/* The last tiles in each direction are not complete. */
#define COLS   50
#define ROWS   40
#define DEPTHS 132
#define TILE_X 32
#define TILE_Y 32
#define TILE_Z 16

struct map_type {
    int file_type;
    /* Type of the tiles in memory when the map is written */
    int tile_type;
    int compression;
};

/* 64 bits which look random and depend only on the cell */
static uint64_t cell_bits(int x, int y, int z)
{
    uint64_t bits = ((uint64_t)z * ROWS + y) * COLS + x + 1;

    bits *= UINT64_C(0x9E3779B97F4A7C15);
    bits = (bits ^ (bits >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    bits = (bits ^ (bits >> 27)) * UINT64_C(0x94D049BB133111EB);
    return bits ^ (bits >> 31);
}

/* A third of the tiles has only nulls, a third has values which compress well
 * and some nulls, and a third has random bytes which do not compress. All
 * values are float values when the file or the tiles in memory have that type.
 */
static double cell_value(const struct map_type *type, int x, int y, int z)
{
    double value;
    int kind = (x / TILE_X + y / TILE_Y + z / TILE_Z) % 3;

    Rast_set_d_null_value(&value, 1);
    if (kind == 1 && (x + y + z) % 7)
        value = (x + 100 * y + 10000 * z) / 4.0;
    else if (kind == 2) {
        uint64_t bits = cell_bits(x, y, z);

        if (type->file_type == FCELL_TYPE || type->tile_type == FCELL_TYPE) {
            float float_value;

            memcpy(&float_value, &bits, sizeof(float));
            if (isfinite(float_value))
                value = float_value;
        }
        else {
            double double_value;

            memcpy(&double_value, &bits, sizeof(double));
            if (isfinite(double_value))
                value = double_value;
        }
    }
    return value;
}

static RASTER3D_Map *open_new_map(const char *name, const struct map_type *type,
                                  int cache)
{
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

    map = Rast3d_open_new_param(name, type->tile_type, cache, &region,
                                type->file_type, type->compression,
                                RASTER3D_MAX_PRECISION, TILE_X, TILE_Y, TILE_Z);
    if (map == NULL)
        G_fatal_error("Unable to create <%s>", name);
    return map;
}

/* Compute the cells of one tile and write them without the cache. Return the
 * value from Rast3d_write_tile(). */
static int write_tile(RASTER3D_Map *map, const struct map_type *type,
                      int tile_index)
{
    int x, y, z;
    int tile_x, tile_y, tile_z;
    static float float_tile[TILE_X * TILE_Y * TILE_Z];
    static double double_tile[TILE_X * TILE_Y * TILE_Z];

    Rast3d_tile_index2tile(map, tile_index, &tile_x, &tile_y, &tile_z);
    for (z = 0; z < TILE_Z; z++)
        for (y = 0; y < TILE_Y; y++)
            for (x = 0; x < TILE_X; x++) {
                int i = (z * TILE_Y + y) * TILE_X + x;
                int col = tile_x * TILE_X + x;
                int row = tile_y * TILE_Y + y;
                int depth = tile_z * TILE_Z + z;

                /* The range should not include cells outside of the map. */
                if (col >= COLS || row >= ROWS || depth >= DEPTHS)
                    double_tile[i] = FLT_MAX;
                else
                    double_tile[i] = cell_value(type, col, row, depth);
                if (Rast_is_d_null_value(&double_tile[i]))
                    Rast_set_f_null_value(&float_tile[i], 1);
                else if (type->tile_type == FCELL_TYPE)
                    float_tile[i] = (float)double_tile[i];
            }
    if (type->tile_type == FCELL_TYPE)
        return Rast3d_write_tile_float(map, tile_index, float_tile);
    return Rast3d_write_tile_double(map, tile_index, double_tile);
}

/* Compare all cells and the range with what was written. Return the number of
 * errors. */
static int check_map(const char *name, const struct map_type *type)
{
    int x, y, z;
    int errors = 0;
    double min, max;
    struct FPRange range;
    RASTER3D_Map *map = Rast3d_open_cell_old(
        name, G_mapset(), RASTER3D_DEFAULT_WINDOW, RASTER3D_TILE_SAME_AS_FILE,
        RASTER3D_USE_CACHE_DEFAULT);

    if (map == NULL)
        G_fatal_error("Unable to open <%s>", name);

    Rast_init_fp_range(&range);
    for (z = 0; z < DEPTHS; z++)
        for (y = 0; y < ROWS; y++)
            for (x = 0; x < COLS; x++) {
                double value = Rast3d_get_double_region(map, x, y, z);
                double expected = cell_value(type, x, y, z);

                if (Rast_is_d_null_value(&expected))
                    errors += !Rast_is_d_null_value(&value);
                else {
                    errors += value != expected;
                    Rast_update_fp_range(expected, &range);
                }
            }

    Rast3d_range_load(map);
    Rast3d_range_min_max(map, &min, &max);
    if (min != range.min || max != range.max) {
        G_message("The range is %g to %g instead of %g to %g", min, max,
                  range.min, range.max);
        errors++;
    }
    Rast3d_close(map);
    return errors;
}

/* Write each tile directly. */
static int test_write_tile(const struct map_type *type)
{
    int i;
    int errors = 0;
    int bytes = 0;
    RASTER3D_Map *map = open_new_map(NAME, type, RASTER3D_NO_CACHE);

    for (i = map->nTiles - 1; i >= 0; i--) {
        errors += write_tile(map, type, i) != 1;
        bytes += map->tileLength[i];
    }
    /* Without compression, only cells inside of the map are in the file. */
    if (type->compression == RASTER3D_NO_COMPRESSION)
        errors +=
            bytes != COLS * ROWS * DEPTHS * Rast3d_length(type->file_type);
    /* A tile can be written only once. */
    errors += write_tile(map, type, 0) != 2;
    errors += !Rast3d_close(map);
    errors += check_map(NAME, type);
    return errors;
}

#ifndef _WIN32
/* Let files have at most so many bytes more than the file of the map has now,
 * as on a disk which is almost full. Without a map, remove the limit. */
static void limit_file_size(RASTER3D_Map *map, int bytes)
{
    struct rlimit limit;
    struct stat file_info;

    if (getrlimit(RLIMIT_FSIZE, &limit) ||
        (map && fstat(map->data_fd, &file_info)))
        G_fatal_error("Unable to get the limit of the file size");
    limit.rlim_cur = map ? (rlim_t)(file_info.st_size + bytes) : limit.rlim_max;
    if (setrlimit(RLIMIT_FSIZE, &limit))
        G_fatal_error("Unable to set the limit of the file size");
}

/* A tile which was written only in part needs to be still missing. It is the
 * first one, so the bytes left in the file do not follow another tile. */
static int test_write_tile_failure(const struct map_type *type)
{
    int i;
    int errors = 0;
    RASTER3D_Map *map = open_new_map(NAME, type, RASTER3D_NO_CACHE);

    for (i = 0; i < map->nTiles; i++) {
        if (i == 0) {
            G_message("A warning about writing should follow.");
            limit_file_size(map, 10);
            errors += write_tile(map, type, i) != 0;
            limit_file_size(NULL, 0);
        }
        errors += write_tile(map, type, i) != 1;
    }
    errors += !Rast3d_close(map);
    errors += check_map(NAME, type);
    return errors;
}
#endif

static int report(const char *test, int type, int errors)
{
    if (errors)
        G_message("%d errors in test %s, type %d", errors, test, type);
    return errors;
}

int unit_test_write_tiles(void)
{
    static const struct map_type types[] = {
        {FCELL_TYPE, FCELL_TYPE, RASTER3D_COMPRESSION},
        {DCELL_TYPE, DCELL_TYPE, RASTER3D_COMPRESSION},
        {FCELL_TYPE, DCELL_TYPE, RASTER3D_COMPRESSION},
        {DCELL_TYPE, FCELL_TYPE, RASTER3D_NO_COMPRESSION}};
    int i;
    int sum = 0;

    G_message("\n++ Running raster3d write unit tests ++");

    for (i = 0; i < 4; i++) {
        sum += report("write_tile", i, test_write_tile(&types[i]));
    }

#ifndef _WIN32
    /* Without this, the process ends when a file reaches the limit. */
    signal(SIGXFSZ, SIG_IGN);
    sum += report("write_tile_failure", 0, test_write_tile_failure(&types[0]));
    sum += report("write_tile_failure", 3, test_write_tile_failure(&types[3]));
#endif

    G_remove("grid3", NAME);

    if (sum > 0)
        G_warning("\n-- raster3d write unit tests failure --");
    else
        G_message("\n-- raster3d write unit tests finished successfully --");

    /* The sum can be a multiple of 256, which would be a zero exit code. */
    return sum > 0;
}
