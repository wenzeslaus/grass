/*****************************************************************************
 *
 * MODULE:       GRASS 3D raster library
 *
 * PURPOSE:      Unit tests of writing rows of cells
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

/* A row which is not written */
#define EMPTY_Y 7
#define EMPTY_Z 3

/* A value after the end of the row, higher than all values in the map */
#define MARKER  99999.0

#define NAME    "test_put_row"

struct map_type {
    int file_type;
    /* Type of the tiles in memory */
    int tile_type;
    int tile_x, tile_y, tile_z;
};

/* The last tiles are only partly in the map, the tiles end where the map ends,
 * or a tile has the width of the map. */
static const struct map_type map_types[] = {
    {FCELL_TYPE, FCELL_TYPE, 4, 4, 3}, {FCELL_TYPE, DCELL_TYPE, 4, 4, 3},
    {DCELL_TYPE, DCELL_TYPE, 4, 4, 3}, {FCELL_TYPE, FCELL_TYPE, 5, 5, 5},
    {DCELL_TYPE, DCELL_TYPE, 5, 5, 5}, {DCELL_TYPE, DCELL_TYPE, 10, 4, 3}};

/* Most of the values are thirds, which differ between float and double. */
static double cell_value(int x, int y, int z)
{
    double value;

    if ((x + y + z) % 7 == 0)
        Rast_set_d_null_value(&value, 1);
    else
        value = (x + 100.0 * y + 10000.0 * z) / 3;
    return value;
}

/* Put a row of values followed by markers for the rest of the last tile */
static int put_row(RASTER3D_Map *map, int y, int z, int type)
{
    int x, status;
    int n = COLS + map->tileX;
    void *row = G_malloc((size_t)n * Rast3d_length(type));

    for (x = 0; x < n; x++) {
        double value = x < COLS ? cell_value(x, y, z) : MARKER;

        Rast3d_copy_values(&value, 0, DCELL_TYPE, row, x, type, 1);
    }
    status = Rast3d_put_row(map, y, z, row, type);
    G_free(row);
    return status;
}

static RASTER3D_Map *open_new_map(const struct map_type *map_type, int cache)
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

    map = Rast3d_open_new_param(NAME, map_type->tile_type, cache, &region,
                                map_type->file_type, RASTER3D_COMPRESSION,
                                RASTER3D_MAX_PRECISION, map_type->tile_x,
                                map_type->tile_y, map_type->tile_z);
    if (map == NULL)
        G_fatal_error("Unable to create <%s>", NAME);
    return map;
}

/* Write the map by tiles or by depths. Return the number of errors. */
static int write_map(const struct map_type *map_type, int type, int cache,
                     int by_tiles)
{
    int y, z, y0, z0;
    int errors = 0;
    int step_y = by_tiles ? map_type->tile_y : ROWS;
    int step_z = by_tiles ? map_type->tile_z : 1;
    RASTER3D_Map *map = open_new_map(map_type, cache);

    for (z0 = 0; z0 < DEPTHS; z0 += step_z)
        for (y0 = 0; y0 < ROWS; y0 += step_y) {
            int tile_index, offset;
            const void *tile;

            for (z = z0; z < z0 + step_z && z < DEPTHS; z++)
                for (y = y0; y < y0 + step_y && y < ROWS; y++)
                    if (y != EMPTY_Y || z != EMPTY_Z)
                        errors += put_row(map, y, z, type) != 1;

            /* The rest of the last tile keeps its null values. */
            if (COLS % map->tileX) {
                Rast3d_coord2tile_index(map, COLS, y0, z0, &tile_index,
                                        &offset);
                tile = Rast3d_get_tile_ptr(map, tile_index);
                errors += !Rast3d_is_null_value_num(
                    G_incr_void_ptr(tile, (size_t)offset *
                                              Rast3d_length(map->typeIntern)),
                    map->typeIntern);
            }
            if (cache == RASTER3D_NO_CACHE) {
                Rast3d_coord2tile_index(map, 0, y0, z0, &tile_index, &offset);
                if (!Rast3d_flush_tile(map, tile_index))
                    G_fatal_error("Unable to write a tile");
            }
        }

    /* There is no tile for these rows. This is the current behavior, not a
     * documented one. */
    errors += put_row(map, 0, DEPTHS + map->tileZ, type) != 0;
    errors += put_row(map, ROWS + map->tileY, DEPTHS - 1, type) != 0;

    if (!Rast3d_close(map))
        G_fatal_error("Unable to close <%s>", NAME);
    return errors;
}

/* Compare the values and the range of the map with the values which were put.
 * Return the number of errors. */
static int check_map(const struct map_type *map_type, int type)
{
    int x, y, z;
    int errors = 0;
    int is_float = type == FCELL_TYPE || map_type->tile_type == FCELL_TYPE;
    double min, max;
    double expected_min = MARKER;
    double expected_max = -MARKER;
    RASTER3D_Map *map;

    map = Rast3d_open_cell_old(NAME, G_mapset(), RASTER3D_DEFAULT_WINDOW,
                               RASTER3D_TILE_SAME_AS_FILE, N_TILES);
    if (map == NULL)
        G_fatal_error("Unable to open <%s>", NAME);

    for (z = 0; z < DEPTHS; z++)
        for (y = 0; y < ROWS; y++)
            for (x = 0; x < COLS; x++) {
                double value = Rast3d_get_double_region(map, x, y, z);
                double expected = cell_value(x, y, z);

                if ((y == EMPTY_Y && z == EMPTY_Z) ||
                    Rast_is_d_null_value(&expected)) {
                    errors += !Rast_is_d_null_value(&value);
                    continue;
                }
                if (is_float)
                    expected = (float)expected;
                /* The range is the one of the values in the tiles. */
                if (expected < expected_min)
                    expected_min = expected;
                if (expected > expected_max)
                    expected_max = expected;
                if (map_type->file_type == FCELL_TYPE)
                    expected = (float)expected;
                errors += value != expected;
            }

    Rast3d_range_load(map);
    Rast3d_range_min_max(map, &min, &max);
    errors += min != expected_min || max != expected_max;

    if (!Rast3d_close(map))
        G_fatal_error("Unable to close <%s>", NAME);
    return errors;
}

static int test_rows(const struct map_type *map_type, int type, int cache,
                     int by_tiles)
{
    int errors = write_map(map_type, type, cache, by_tiles);

    errors += check_map(map_type, type);
    if (errors)
        G_message("%d errors with %s values, %s tiles with %d columns, "
                  "%s file, %d tiles in cache%s",
                  errors, type == DCELL_TYPE ? "DCELL" : "FCELL",
                  map_type->tile_type == DCELL_TYPE ? "DCELL" : "FCELL",
                  map_type->tile_x,
                  map_type->file_type == DCELL_TYPE ? "DCELL" : "FCELL", cache,
                  by_tiles ? ", written by tiles" : "");
    return errors;
}

/* A row in several tiles is not written without a cache. */
static int test_without_cache(const struct map_type *map_type, int type)
{
    int tile_index, offset;
    int errors = 0;
    const void *tile;
    RASTER3D_Map *map = open_new_map(map_type, RASTER3D_NO_CACHE);

    errors += put_row(map, 0, 0, type) != 0;
    /* The first cell with a value */
    Rast3d_coord2tile_index(map, 1, 0, 0, &tile_index, &offset);
    tile = Rast3d_get_tile_ptr(map, tile_index);
    errors += !Rast3d_is_null_value_num(
        G_incr_void_ptr(tile, (size_t)offset * Rast3d_length(map->typeIntern)),
        map->typeIntern);
    if (!Rast3d_close(map))
        G_fatal_error("Unable to close <%s>", NAME);
    if (errors)
        G_message("%d errors with a row in several tiles without a cache",
                  errors);
    return errors;
}

int unit_test_put_row(void)
{
    static const int types[] = {FCELL_TYPE, DCELL_TYPE};
    static const int caches[] = {1, 2, N_TILES};
    size_t i, j, k;
    int sum = 0;

    G_message("\n++ Running raster3d put row unit tests ++");

    for (i = 0; i < sizeof(map_types) / sizeof(map_types[0]); i++)
        for (j = 0; j < sizeof(types) / sizeof(types[0]); j++) {
            for (k = 0; k < sizeof(caches) / sizeof(caches[0]); k++) {
                sum += test_rows(&map_types[i], types[j], caches[k], FALSE);
                sum += test_rows(&map_types[i], types[j], caches[k], TRUE);
            }
            /* Without a cache, a row needs to be in one tile and the tile needs
             * to be written before the next one is used. */
            if (map_types[i].tile_x >= COLS)
                sum +=
                    test_rows(&map_types[i], types[j], RASTER3D_NO_CACHE, TRUE);
            else
                sum += test_without_cache(&map_types[i], types[j]);
        }
    G_remove("grid3", NAME);

    if (sum > 0)
        G_warning("\n-- raster3d put row unit tests failure --");
    else
        G_message("\n-- raster3d put row unit tests finished successfully --");

    /* The sum can be a multiple of 256, which would be a zero exit code. */
    return sum > 0;
}
