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

/* Size of the cells, not exact in binary, so that coordinates are rounded */
#define RES     0.1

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
    region->north = ROWS * RES;
    region->south = 0;
    region->east = COLS * RES;
    region->west = 0;
    region->top = DEPTHS * RES;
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

/* Expected result of Rast3d_get_block() */
static double region_value(RASTER3D_Map *map, int x, int y, int z, int type)
{
    double value = cell_value(x, y, z, Rast3d_mask_is_on(map));

    if (Rast3d_file_type_map(map) == FCELL_TYPE || type == FCELL_TYPE)
        value = (float)value;
    return value;
}

/* Expected result of Rast3d_get_block_window() */
static double window_value(RASTER3D_Map *map, int x, int y, int z, int type)
{
    double buffer, value;

    if (x < 0 || y < 0 || z < 0 || x >= map->window.cols ||
        y >= map->window.rows || z >= map->window.depths) {
        Rast_set_d_null_value(&value, 1);
        return value;
    }
    Rast3d_get_value(map, x, y, z, &buffer, type);
    Rast3d_copy_values(&buffer, 0, type, &value, 0, DCELL_TYPE, 1);
    return value;
}

/* Read one block and compare it. Return the number of errors. */
static int check_block(RASTER3D_Map *map, const struct range *xs,
                       const struct range *ys, const struct range *zs, int type,
                       void (*get_block)(RASTER3D_Map *, int, int, int, int,
                                         int, int, void *, int),
                       double (*get_expected)(RASTER3D_Map *, int, int, int,
                                              int))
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

    get_block(map, xs->start, ys->start, zs->start, xs->size, ys->size,
              zs->size, G_incr_void_ptr(buffer, length), type);

    i = 1;
    for (z = zs->start; z < zs->start + zs->size; z++)
        for (y = ys->start; y < ys->start + ys->size; y++)
            for (x = xs->start; x < xs->start + xs->size; x++, i++) {
                double value, expected = get_expected(map, x, y, z, type);

                Rast3d_copy_values(buffer, i, type, &value, 0, DCELL_TYPE, 1);
                if (Rast_is_d_null_value(&expected))
                    errors += !Rast_is_d_null_value(&value);
                else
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
                errors += check_block(map, &xs[x], &ys[y], &zs[z], FCELL_TYPE,
                                      Rast3d_get_block, region_value);
                errors += check_block(map, &xs[x], &ys[y], &zs[z], DCELL_TYPE,
                                      Rast3d_get_block, region_value);
            }

    if (!Rast3d_close(map))
        G_fatal_error("Unable to close <%s>", NAME);
    if (errors)
        G_message("%d errors with %s map, %d tiles in cache%s", errors,
                  map_type == DCELL_TYPE ? "DCELL" : "FCELL", cache,
                  mask ? ", and mask" : "");
    return errors;
}

struct window {
    const char *name;
    double north, south, east, west, top, bottom;
    int rows, cols, depths;
};

/* Edges in cells of the map. The map is 15, 0, 10, 0, 5, 0 with 15, 10, and 5
 * cells. */
static const struct window windows[] = {
    {"same", 15, 0, 10, 0, 5, 0, 15, 10, 5},
    {"subset", 12, 3, 9, 2, 4, 1, 9, 7, 3},
    {"larger", 17, -3, 14, -1, 7, -2, 20, 15, 9},
    {"shifted", 18, 3, 14, 4, 7, 2, 15, 10, 5},
    {"shifted by a part of a cell", 14.3, -0.7, 10.7, 0.7, 5.7, 0.7, 15, 10, 5},
    /* The centers of cells are on edges of cells of the map, so rounding
     * decides which cell is used. */
    {"rows between rows", 17.5, 2.5, 10, 0, 5, 0, 15, 10, 5},
    {"columns between columns", 15, 0, 10.5, 0.5, 5, 0, 15, 10, 5},
    {"depths between depths", 15, 0, 10, 0, 7.5, 2.5, 15, 10, 5},
    /* The cells are in consecutive cells of the map. */
    {"slightly coarser", 15, -0.5, 10.4, 0, 5.4, 0, 15, 10, 5},
    {"slightly finer", 15, 0.5, 9.7, 0, 4.8, 0, 15, 10, 5},
    {"outside", 40, 25, 30, 20, 25, 20, 15, 10, 5},
    {"finer", 15, 0, 10, 0, 5, 0, 30, 20, 10},
    {"coarser", 15, 0, 10, 0, 5, 0, 5, 5, 2},
    {"finer rows, coarser columns", 15, 0, 10, 0, 5, 0, 30, 5, 5},
    /* One number differs from the map. */
    {"other north", 19, 0, 10, 0, 5, 0, 15, 10, 5},
    {"other south", 15, 5, 10, 0, 5, 0, 15, 10, 5},
    {"other east", 15, 0, 13, 0, 5, 0, 15, 10, 5},
    {"other west", 15, 0, 10, 4, 5, 0, 15, 10, 5},
    {"other top", 15, 0, 10, 0, 7, 0, 15, 10, 5},
    {"other bottom", 15, 0, 10, 0, 5, 2, 15, 10, 5},
    {"other rows", 15, 0, 10, 0, 5, 0, 12, 10, 5},
    {"other columns", 15, 0, 10, 0, 5, 0, 15, 13, 5},
    {"fewer depths", 15, 0, 10, 0, 5, 0, 15, 10, 4},
    {"more depths", 15, 0, 10, 0, 5, 0, 15, 10, 15}};

#define N_WINDOW_RANGES 6

/* Fill the ranges for a dimension with the given number of cells in the
 * window */
static void fill_window_ranges(struct range *ranges, int cells)
{
    const struct range values[N_WINDOW_RANGES] = {
        {1, 1},         /* one cell */
        {1, 2},         /* inside */
        {0, cells},     /* whole window */
        {-1, 2},        /* partly before the window */
        {cells - 1, 2}, /* partly after the window */
        {cells, 2}      /* after the window */
    };
    int i;

    for (i = 0; i < N_WINDOW_RANGES; i++)
        ranges[i] = values[i];
}

/* A resampling function which is not the nearest neighbor */
static void next_column(RASTER3D_Map *map, int x, int y, int z, void *value,
                        int type)
{
    Rast3d_nearest_neighbor(map, x + 1, y, z, value, type);
}

static int test_window_blocks(const struct window *window, int map_type,
                              int cache, int mask,
                              void (*resample)(RASTER3D_Map *, int, int, int,
                                               void *, int))
{
    int x, y, z;
    int errors = 0;
    struct range xs[N_WINDOW_RANGES], ys[N_WINDOW_RANGES], zs[N_WINDOW_RANGES];
    RASTER3D_Region region;
    RASTER3D_Map *map;

    fill_region(&region);
    region.north = window->north * RES;
    region.south = window->south * RES;
    region.east = window->east * RES;
    region.west = window->west * RES;
    region.top = window->top * RES;
    region.bottom = window->bottom * RES;
    region.rows = window->rows;
    region.cols = window->cols;
    region.depths = window->depths;
    map = Rast3d_open_cell_old(NAME, G_mapset(), &region,
                               RASTER3D_TILE_SAME_AS_FILE, cache);
    if (map == NULL)
        G_fatal_error("Unable to open <%s>", NAME);
    if (mask)
        Rast3d_mask_on(map);
    Rast3d_set_resampling_fun(map, resample);

    fill_window_ranges(xs, window->cols);
    fill_window_ranges(ys, window->rows);
    fill_window_ranges(zs, window->depths);
    for (z = 0; z < N_WINDOW_RANGES; z++)
        for (y = 0; y < N_WINDOW_RANGES; y++)
            for (x = 0; x < N_WINDOW_RANGES; x++) {
                errors += check_block(map, &xs[x], &ys[y], &zs[z], FCELL_TYPE,
                                      Rast3d_get_block_window, window_value);
                errors += check_block(map, &xs[x], &ys[y], &zs[z], DCELL_TYPE,
                                      Rast3d_get_block_window, window_value);
            }

    if (!Rast3d_close(map))
        G_fatal_error("Unable to close <%s>", NAME);
    if (errors)
        G_message("%d errors in window <%s> with %s map, %d tiles in cache%s%s",
                  errors, window->name,
                  map_type == DCELL_TYPE ? "DCELL" : "FCELL", cache,
                  mask ? ", and mask" : "",
                  resample == next_column ? ", and own resampling" : "");
    return errors;
}

int unit_test_get_block(void)
{
    static const int caches[] = {RASTER3D_NO_CACHE, 1, 2, N_TILES};
    size_t i, j, k;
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
            for (k = 0; k < sizeof(windows) / sizeof(windows[0]); k++) {
                sum += test_window_blocks(&windows[k], map_types[i].type,
                                          caches[j], FALSE,
                                          Rast3d_nearest_neighbor);
                sum += test_window_blocks(&windows[k], map_types[i].type,
                                          caches[j], TRUE,
                                          Rast3d_nearest_neighbor);
            }
            sum += test_window_blocks(&windows[0], map_types[i].type, caches[j],
                                      FALSE, next_column);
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
