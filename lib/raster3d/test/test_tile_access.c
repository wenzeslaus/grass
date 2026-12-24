/*****************************************************************************
 *
 * MODULE:       GRASS 3D raster library
 *
 * PURPOSE:      Unit tests of getting and putting values in changing order
 *               and with tiles leaving the cache in between
 *
 * SPDX-FileCopyrightText: 2026 GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 *****************************************************************************/

#include <grass/raster.h>

#include "test_raster3d_lib.h"

/* The sizes are not multiples of the tile sizes. There are 3 x 4 x 2 tiles. */
#define COLS    10
#define ROWS    15
#define DEPTHS  5
#define TILE_X  4
#define TILE_Y  4
#define TILE_Z  3
#define N_TILES 24

/* A value which is not in any of the maps */
#define MARKER  -5.0

static const int cache_sizes[] = {1, 2, N_TILES};
static const int n_cache_sizes = sizeof(cache_sizes) / sizeof(cache_sizes[0]);

static const char *type_name(int type)
{
    return type == DCELL_TYPE ? "DCELL" : "FCELL";
}

/* Most of the values are thirds, which differ between float and double.
 * The sign distinguishes two maps. Cells outside of the map are null. */
static double cell_value(int x, int y, int z, int sign, int type)
{
    double value;

    if (x < 0 || y < 0 || z < 0 || x >= COLS || y >= ROWS || z >= DEPTHS) {
        Rast_set_d_null_value(&value, 1);
        return value;
    }
    value = sign * (x + 100.0 * y + 10000.0 * z) / 3;
    return type == FCELL_TYPE ? (float)value : value;
}

static int is_same(double value, double expected)
{
    if (Rast_is_d_null_value(&expected))
        return Rast_is_d_null_value(&value);
    return value == expected;
}

/* Compare the results of all functions which get a value by region
 * coordinates. Return the number of errors. */
static int check_value(RASTER3D_Map *map, int x, int y, int z, double expected)
{
    int errors = 0;
    float expected_float;
    float float_value = Rast3d_get_float_region(map, x, y, z);
    double value;

    if (Rast_is_d_null_value(&expected)) {
        errors += !Rast_is_f_null_value(&float_value);
    }
    else {
        expected_float = (float)expected;
        errors += float_value != expected_float;
    }
    errors += !is_same(Rast3d_get_double_region(map, x, y, z), expected);
    Rast3d_get_value_region(map, x, y, z, &value, DCELL_TYPE);
    errors += !is_same(value, expected);
    if (errors)
        G_message("Error at %d %d %d: %g instead of %g", x, y, z, value,
                  expected);
    return errors;
}

static int check_cell(RASTER3D_Map *map, int x, int y, int z, int sign,
                      int type)
{
    return check_value(map, x, y, z, cell_value(x, y, z, sign, type));
}

static int check_all_cells(RASTER3D_Map *map, int sign, int type)
{
    int x, y, z;
    int errors = 0;

    for (z = 0; z < DEPTHS; z++)
        for (y = 0; y < ROWS; y++)
            for (x = 0; x < COLS; x++)
                errors += check_cell(map, x, y, z, sign, type);
    return errors;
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

static RASTER3D_Map *open_new(const char *name, int file_type, int cache)
{
    RASTER3D_Region region;
    RASTER3D_Map *map;

    fill_region(&region);
    /* Tiles in memory are double for both types of files. Compression is always
     * used, because the first tile of an uncompressed map cannot be read back
     * until the map is closed. */
    map = Rast3d_open_new_param(name, DCELL_TYPE, cache, &region, file_type,
                                RASTER3D_COMPRESSION, RASTER3D_MAX_PRECISION,
                                TILE_X, TILE_Y, TILE_Z);
    if (map == NULL)
        G_fatal_error("Unable to create <%s>", name);
    return map;
}

static RASTER3D_Map *open_old(const char *name, int type, int cache)
{
    RASTER3D_Region region;
    RASTER3D_Map *map;

    fill_region(&region);
    map = Rast3d_open_cell_old(name, G_mapset(), &region, type, cache);
    if (map == NULL)
        G_fatal_error("Unable to open <%s>", name);
    return map;
}

static void close_map(RASTER3D_Map *map)
{
    if (!Rast3d_close(map))
        G_fatal_error("Unable to close a map");
}

static void put_cell(RASTER3D_Map *map, int x, int y, int z, int sign)
{
    if (!Rast3d_put_double(map, x, y, z, cell_value(x, y, z, sign, DCELL_TYPE)))
        G_fatal_error("Unable to put a value");
}

/* Write two maps at the same time, going from both ends to the middle, so
 * that the tile changes with each value. */
static int write_alternating(const char *name, const char *name2, int type,
                             int cache)
{
    int x, y, z;
    int errors = 0;
    double null;
    RASTER3D_Map *map = open_new(name, type, cache);
    RASTER3D_Map *map2 = open_new(name2, type, cache);

    Rast_set_d_null_value(&null, 1);

    for (z = 0; z < DEPTHS; z++)
        for (y = 0; y < ROWS; y++)
            for (x = 0; x < COLS; x++) {
                int x2 = COLS - 1 - x, y2 = ROWS - 1 - y, z2 = DEPTHS - 1 - z;

                /* A value which is overwritten in a different tile order */
                Rast3d_put_float(map, x2, y2, z2, 1);
                errors += check_value(map, x2, y2, z2, 1);
                put_cell(map, x, y, z, 1);
                put_cell(map2, x, y, z, -1);
                put_cell(map, x2, y2, z2, 1);
                errors += check_cell(map, x, y, z, 1, DCELL_TYPE);
                errors += check_cell(map2, x, y, z, -1, DCELL_TYPE);
                errors += check_cell(map, x2, y2, z2, 1, DCELL_TYPE);
                /* The other half was not written yet. */
                if (2 * z < DEPTHS - 1)
                    errors += check_value(map2, x2, y2, z2, null);
            }

    /* The last tile has cells outside of the map. */
    Rast3d_put_double(map, COLS, ROWS - 1, DEPTHS - 1, 1);
    errors += check_value(map, COLS, ROWS - 1, DEPTHS - 1, null);
    errors += check_cell(map, COLS - 1, ROWS - 1, DEPTHS - 1, 1, DCELL_TYPE);
    errors += check_value(map, COLS, ROWS - 1, DEPTHS - 1, null);

    errors += check_all_cells(map, 1, DCELL_TYPE);
    errors += check_all_cells(map2, -1, DCELL_TYPE);
    close_map(map);
    close_map(map2);
    return errors;
}

/* Read two maps at the same time, going from both ends to the middle. The
 * loops include cells outside of the maps. Some of those are in the tiles at
 * the edges. */
static int read_alternating(const char *name, const char *name2, int type,
                            int cache)
{
    int x, y, z;
    int errors = 0;
    RASTER3D_Map *map = open_old(name, type, cache);
    RASTER3D_Map *map2 = open_old(name2, type, cache);

    for (z = -1; z <= DEPTHS; z++)
        for (y = -1; y <= ROWS; y++)
            for (x = -1; x <= COLS + 1; x++) {
                errors += check_cell(map, x, y, z, 1, type);
                errors += check_cell(map2, x, y, z, -1, type);
                errors += check_cell(map, COLS - 1 - x, ROWS - 1 - y,
                                     DEPTHS - 1 - z, 1, type);
                errors += check_cell(map, x, y, z, 1, type);
            }
    errors += check_all_cells(map, 1, type);
    close_map(map);
    close_map(map2);
    return errors;
}

static int test_alternating(int type)
{
    int i;
    int errors = 0;
    const char *name = "test_tile_access";
    const char *name2 = "test_tile_access_2";

    G_message("Testing alternating access to two %s maps", type_name(type));

    for (i = 0; i < n_cache_sizes; i++) {
        int j;

        errors += write_alternating(name, name2, type, cache_sizes[i]);
        for (j = 0; j < n_cache_sizes; j++)
            errors += read_alternating(name, name2, type, cache_sizes[j]);
        errors += read_alternating(name, name2, type, RASTER3D_NO_CACHE);
        if (type == DCELL_TYPE)
            errors += read_alternating(name, name2, FCELL_TYPE, cache_sizes[i]);
    }
    G_remove("grid3", name);
    G_remove("grid3", name2);
    if (errors)
        G_message("Error in alternating access: %d errors", errors);
    return errors;
}

/* Flushed tiles are read from the file, which is visible as the change from
 * double to float. */
static int test_flush(int cache)
{
    int errors = 0;
    int x, y, z;
    const char *name = "test_tile_access";
    RASTER3D_Map *map = open_new(name, FCELL_TYPE, cache);

    G_message("Testing flushing of tiles with %d tiles in cache", cache);

    for (z = 0; z < DEPTHS; z++)
        for (y = 0; y < ROWS; y++)
            for (x = 0; x < COLS; x++)
                put_cell(map, x, y, z, 1);

    /* Flush the tile which was used last. */
    errors += check_cell(map, 1, 1, 0, 1, DCELL_TYPE);
    Rast3d_flush_tile(map, 0);
    errors += check_cell(map, 1, 1, 0, 1, FCELL_TYPE);

    /* A tile can be changed only in the cache once it is in the file. */
    Rast3d_flush_tile(map, 0);
    Rast3d_put_double(map, 1, 1, 0, MARKER);
    errors += check_value(map, 1, 1, 0, MARKER);
    Rast3d_flush_tile(map, 0);
    errors += check_cell(map, 1, 1, 0, 1, FCELL_TYPE);

    /* Flush a different tile, which can replace the last one in the cache. */
    errors += check_cell(map, 2, 5, 0, 1, DCELL_TYPE);
    Rast3d_flush_tile(map, 4);
    errors += check_cell(map, 2, 5, 0, 1, DCELL_TYPE);

    errors += check_cell(map, 6, 1, 0, 1, DCELL_TYPE);
    Rast3d_flush_tiles_in_cube(map, TILE_X, 0, 0, 2 * TILE_X - 1, TILE_Y - 1,
                               TILE_Z - 1);
    errors += check_cell(map, 6, 1, 0, 1, FCELL_TYPE);

    errors += check_cell(map, 8, 14, 4, 1, DCELL_TYPE);
    Rast3d_flush_all_tiles(map);
    errors += check_cell(map, 8, 14, 4, 1, FCELL_TYPE);
    errors += check_all_cells(map, 1, FCELL_TYPE);
    close_map(map);

    map = open_old(name, FCELL_TYPE, cache);
    errors += check_all_cells(map, 1, FCELL_TYPE);
    close_map(map);
    G_remove("grid3", name);
    if (errors)
        G_message("Error in flushing: %d errors", errors);
    return errors;
}

/* Without the cache, each tile needs to be flushed before the next one. */
static int test_write_no_cache(void)
{
    int errors = 0;
    int x, y, z, tile;
    const char *name = "test_tile_access";
    RASTER3D_Map *map = open_new(name, FCELL_TYPE, RASTER3D_NO_CACHE);

    G_message("Testing writing without cache");

    for (tile = 0; tile < N_TILES; tile++) {
        int x0, y0, z0;

        Rast3d_tile_index_origin(map, tile, &x0, &y0, &z0);
        for (z = z0; z < z0 + TILE_Z && z < DEPTHS; z++)
            for (y = y0; y < y0 + TILE_Y && y < ROWS; y++)
                for (x = x0; x < x0 + TILE_X && x < COLS; x++) {
                    put_cell(map, x, y, z, 1);
                    errors += check_cell(map, x, y, z, 1, DCELL_TYPE);
                }
        Rast3d_flush_tile(map, tile);
        errors += check_cell(map, x0, y0, z0, 1, DCELL_TYPE);
        if (tile > 0) {
            errors += check_cell(map, 1, 1, 0, 1, FCELL_TYPE);
            errors += check_cell(map, x0, y0, z0, 1, FCELL_TYPE);
        }
    }
    errors += check_all_cells(map, 1, FCELL_TYPE);
    close_map(map);
    G_remove("grid3", name);
    if (errors)
        G_message("Error in writing without cache: %d errors", errors);
    return errors;
}

/* Change a value directly in the tile in memory. The change is lost when the
 * tile leaves the cache, because the map is open for reading. */
static int mark_tile(RASTER3D_Map *map)
{
    double *tile = Rast3d_get_tile_ptr(map, 0);

    tile[TILE_X + 1] = MARKER;
    return check_value(map, 1, 1, 0, MARKER);
}

/* Check if the marked tile stays in a cache of 4 tiles when 4 other tiles are
 * used after it. */
static int check_marked_tile(RASTER3D_Map *map, int stays, const char *text)
{
    int errors = 0;

    errors += check_value(map, 1, 1, 0, MARKER);
    errors += check_cell(map, 5, 1, 0, 1, DCELL_TYPE);
    errors += check_cell(map, 9, 1, 0, 1, DCELL_TYPE);
    errors += check_cell(map, 1, 5, 0, 1, DCELL_TYPE);
    errors += check_cell(map, 5, 5, 0, 1, DCELL_TYPE);
    if (stays)
        errors += check_value(map, 1, 1, 0, MARKER);
    else
        errors += check_cell(map, 1, 1, 0, 1, DCELL_TYPE);
    if (errors)
        G_message("Error in the use of the cache with %s", text);
    close_map(map);
    return errors;
}

/* Tiles are locked in the cache when they are used, also when it is the tile
 * which was used right before the change of the locks. This relies on the order
 * in which the current cache replaces tiles. */
static int test_locks(void)
{
    int errors = 0;
    int x, y, z;
    const char *name = "test_tile_access";
    RASTER3D_Map *map = open_new(name, DCELL_TYPE, N_TILES);

    G_message("Testing locks of tiles and removing them from the cache");

    for (z = 0; z < DEPTHS; z++)
        for (y = 0; y < ROWS; y++)
            for (x = 0; x < COLS; x++)
                put_cell(map, x, y, z, 1);
    close_map(map);

    map = open_old(name, DCELL_TYPE, 4);
    errors += mark_tile(map);
    errors += check_marked_tile(map, 0, "no locks");

    map = open_old(name, DCELL_TYPE, 4);
    errors += mark_tile(map);
    Rast3d_autolock_on(map);
    errors += check_marked_tile(map, 1, "Rast3d_autolock_on");

    map = open_old(name, DCELL_TYPE, 4);
    Rast3d_autolock_on(map);
    errors += mark_tile(map);
    Rast3d_unlock_all(map);
    errors += check_marked_tile(map, 1, "Rast3d_unlock_all");

    map = open_old(name, DCELL_TYPE, 4);
    Rast3d_autolock_on(map);
    errors += mark_tile(map);
    Rast3d_unlock_tile(map, 0);
    errors += check_marked_tile(map, 1, "Rast3d_unlock_tile");

    map = open_old(name, DCELL_TYPE, 4);
    Rast3d_min_unlocked(map, 4);
    Rast3d_autolock_on(map);
    errors += mark_tile(map);
    Rast3d_min_unlocked(map, 1);
    errors += check_marked_tile(map, 1, "Rast3d_min_unlocked");

    /* Only the marked tile is removed from the cache. */
    map = open_old(name, DCELL_TYPE, 4);
    errors += mark_tile(map);
    Rast3d__remove_tile(map, 0);
    errors += check_cell(map, 1, 1, 0, 1, DCELL_TYPE);
    close_map(map);

    /* All tiles are removed from the cache. */
    map = open_old(name, DCELL_TYPE, 4);
    errors += mark_tile(map);
    Rast3d_flush_all_tiles(map);
    errors += check_cell(map, 1, 1, 0, 1, DCELL_TYPE);
    close_map(map);

    /* The only tile in the cache is replaced without getting a value. */
    map = open_old(name, DCELL_TYPE, 1);
    errors += check_cell(map, 1, 1, 0, 1, DCELL_TYPE);
    Rast3d_tile_load(map, N_TILES - 1);
    errors += check_cell(map, 1, 1, 0, 1, DCELL_TYPE);
    close_map(map);

    G_remove("grid3", name);
    if (errors)
        G_message("Error in locks: %d errors", errors);
    return errors;
}

int unit_test_tile_access(void)
{
    int i;
    int sum = 0;

    G_message("\n++ Running raster3d tile access unit tests ++");

    sum += test_alternating(DCELL_TYPE);
    sum += test_alternating(FCELL_TYPE);
    for (i = 0; i < n_cache_sizes; i++)
        sum += test_flush(cache_sizes[i]);
    sum += test_write_no_cache();
    sum += test_locks();

    if (sum > 0)
        G_warning("\n-- raster3d tile access unit tests failure --");
    else
        G_message(
            "\n-- raster3d tile access unit tests finished successfully --");

    /* The sum can be a multiple of 256, which would be a zero exit code. */
    return sum > 0;
}
