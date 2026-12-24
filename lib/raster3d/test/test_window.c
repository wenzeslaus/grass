/*****************************************************************************
 *
 * MODULE:       GRASS 3D raster library
 *
 * PURPOSE:      Unit tests of reading with a window set for an open map
 *
 * SPDX-FileCopyrightText: 2026 GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 *****************************************************************************/

#include <math.h>

#include <grass/raster.h>

#include "test_raster3d_lib.h"

#define NORTH   8500
#define SOUTH   1000
#define EAST    10000
#define WEST    5000
#define TOP     1000
#define BOTTOM  0
#define NS_CELL 500
#define EW_CELL 500
#define TB_CELL 200
#define ROWS    15
#define COLS    10
#define DEPTHS  5

struct window_case {
    const char *description;
    double north, south, east, west, top, bottom;
    int rows, cols, depths;
};

/* Each window differs from the region of the map in as few values as possible,
 * so that a comparison which misses one of them gives wrong values. */
static const struct window_case window_cases[] = {
    {"more rows", NORTH, SOUTH, EAST, WEST, TOP, BOTTOM, 2 * ROWS, COLS,
     DEPTHS},
    {"more columns", NORTH, SOUTH, EAST, WEST, TOP, BOTTOM, ROWS, 2 * COLS,
     DEPTHS},
    {"more depths", NORTH, SOUTH, EAST, WEST, TOP, BOTTOM, ROWS, COLS,
     2 * DEPTHS},
    {"shifted north", NORTH + NS_CELL, SOUTH + NS_CELL, EAST, WEST, TOP, BOTTOM,
     ROWS, COLS, DEPTHS},
    {"shifted east", NORTH, SOUTH, EAST + EW_CELL, WEST + EW_CELL, TOP, BOTTOM,
     ROWS, COLS, DEPTHS},
    {"shifted up", NORTH, SOUTH, EAST, WEST, TOP + TB_CELL, BOTTOM + TB_CELL,
     ROWS, COLS, DEPTHS},
    {"other north", NORTH + ROWS * NS_CELL, SOUTH, EAST, WEST, TOP, BOTTOM,
     ROWS, COLS, DEPTHS},
    {"other south", NORTH, SOUTH - ROWS * NS_CELL, EAST, WEST, TOP, BOTTOM,
     ROWS, COLS, DEPTHS},
    {"other east", NORTH, SOUTH, EAST + COLS * EW_CELL, WEST, TOP, BOTTOM, ROWS,
     COLS, DEPTHS},
    {"other west", NORTH, SOUTH, EAST, WEST - COLS * EW_CELL, TOP, BOTTOM, ROWS,
     COLS, DEPTHS},
    {"other top", NORTH, SOUTH, EAST, WEST, TOP + DEPTHS * TB_CELL, BOTTOM,
     ROWS, COLS, DEPTHS},
    {"other bottom", NORTH, SOUTH, EAST, WEST, TOP, BOTTOM - DEPTHS * TB_CELL,
     ROWS, COLS, DEPTHS},
};

static const struct window_case same_as_map = {
    "same as map", NORTH, SOUTH, EAST, WEST, TOP, BOTTOM, ROWS, COLS, DEPTHS};

static double cell_value(int x, int y, int z)
{
    return x + 100.0 * y + 10000.0 * z;
}

static int is_same(double value, double expected)
{
    if (Rast_is_d_null_value(&expected))
        return Rast_is_d_null_value(&value);
    return value == expected;
}

static void fill_region(RASTER3D_Region *region,
                        const struct window_case *window)
{
    /* Projection and zone need to agree with the project. */
    Rast3d_get_window(region);
    region->north = window->north;
    region->south = window->south;
    region->east = window->east;
    region->west = window->west;
    region->top = window->top;
    region->bottom = window->bottom;
    region->rows = window->rows;
    region->cols = window->cols;
    region->depths = window->depths;
    Rast3d_adjust_region(region);
}

/* Set the window and compare all values with those of the map cells which
 * contain the centers of the window cells. The loops include one cell outside
 * of the window on each side. */
static int check_window(RASTER3D_Map *map, const struct window_case *window)
{
    int x, y, z;
    int errors = 0;
    RASTER3D_Region region;

    fill_region(&region, window);
    Rast3d_set_window_map(map, &region);

    for (z = -1; z <= window->depths; z++) {
        for (y = -1; y <= window->rows; y++) {
            for (x = -1; x <= window->cols; x++) {
                double north = window->north - (y + 0.5) * region.ns_res;
                double east = window->west + (x + 0.5) * region.ew_res;
                double top = window->bottom + (z + 0.5) * region.tb_res;
                double expected, value;

                if (north > NORTH || north <= SOUTH || east < WEST ||
                    east >= EAST || top < BOTTOM || top >= TOP)
                    Rast_set_d_null_value(&expected, 1);
                else
                    expected = cell_value((int)floor((east - WEST) / EW_CELL),
                                          (int)floor((NORTH - north) / NS_CELL),
                                          (int)floor((top - BOTTOM) / TB_CELL));

                Rast3d_get_value(map, x, y, z, &value, DCELL_TYPE);
                errors += !is_same(value, expected);
                errors += !is_same(Rast3d_get_double(map, x, y, z), expected);
                errors += !is_same(Rast3d_get_float(map, x, y, z), expected);

                if (x < 0 || y < 0 || z < 0 || x >= window->cols ||
                    y >= window->rows || z >= window->depths)
                    continue;
                Rast3d_get_window_value(map, north, east, top, &value,
                                        DCELL_TYPE);
                errors += !is_same(value, expected);
            }
        }
    }
    if (errors)
        G_message("Error in window <%s>: %d wrong values", window->description,
                  errors);
    return errors;
}

/* Switch between the window which is the same as the map and other windows. */
static int check_all_windows(RASTER3D_Map *map)
{
    size_t i;
    int errors = check_window(map, &same_as_map);

    for (i = 0; i < sizeof(window_cases) / sizeof(window_cases[0]); i++) {
        errors += check_window(map, &window_cases[i]);
        errors += check_window(map, &same_as_map);
    }
    return errors;
}

/* A resampling function with a result which no other function gives */
static void negative_index(RASTER3D_Map *map G_UNUSED, int x, int y, int z,
                           void *value, int type)
{
    if (type == FCELL_TYPE)
        *(float *)value = (float)(-1 - cell_value(x, y, z));
    else
        *(double *)value = -1 - cell_value(x, y, z);
}

static int check_resampling_fun(RASTER3D_Map *map, resample_fn *expected)
{
    resample_fn *current;

    Rast3d_get_resampling_fun(map, &current);
    if (current == expected)
        return 0;
    G_message("Error in Rast3d_get_resampling_fun");
    return 1;
}

/* The resampling function is independent of the window. */
static int check_custom_resampling(RASTER3D_Map *map)
{
    int i;
    int errors = 0;
    RASTER3D_Region same, finer;
    RASTER3D_Region *windows[4];
    resample_fn *nearest;

    fill_region(&same, &same_as_map);
    fill_region(&finer, &window_cases[0]);
    windows[0] = windows[2] = &same;
    windows[1] = windows[3] = &finer;

    Rast3d_get_nearest_neighbor_fun_ptr(&nearest);

    /* The function set by a caller stays when the window changes. */
    Rast3d_set_window_map(map, &finer);
    Rast3d_set_resampling_fun(map, negative_index);
    for (i = 0; i < 4; i++) {
        Rast3d_set_window_map(map, windows[i]);
        errors += check_resampling_fun(map, negative_index);
        errors += Rast3d_get_double(map, 3, 8, 2) != -1 - cell_value(3, 8, 2);
        errors += Rast3d_get_float(map, 3, 8, 2) != -1 - cell_value(3, 8, 2);
    }

    /* This library function has the type of a resampling function. When a
     * caller sets it, it applies to other windows, too. */
    Rast3d_set_window_map(map, &same);
    Rast3d_set_resampling_fun(map, Rast3d_get_value_region);
    for (i = 0; i < 4; i++) {
        Rast3d_set_window_map(map, windows[i]);
        errors += check_resampling_fun(map, Rast3d_get_value_region);
        errors += Rast3d_get_double(map, 3, 8, 2) != cell_value(3, 8, 2);
    }

    /* Return to the default function in each of the windows. */
    for (i = 0; i < 4; i++) {
        Rast3d_set_resampling_fun(map, negative_index);
        Rast3d_set_window_map(map, windows[i]);
        Rast3d_set_resampling_fun(map, nearest);
        errors += check_resampling_fun(map, nearest);
        errors += Rast3d_get_double(map, 3, 8, 2) !=
                  cell_value(3, windows[i] == &same ? 8 : 4, 2);
        errors += check_all_windows(map);
        errors += check_resampling_fun(map, nearest);
    }
    if (errors)
        G_message("Error in custom resampling: %d errors", errors);
    return errors;
}

static int test_window_type(int type)
{
    int x, y, z;
    size_t i;
    int errors = 0;
    RASTER3D_Region region, window;
    RASTER3D_Map *map;
    const char *name = "test_window";

    G_message("Testing windows of a %s map",
              type == DCELL_TYPE ? "DCELL" : "FCELL");

    fill_region(&region, &same_as_map);
    map = Rast3d_open_new_opt_tile_size(name, RASTER3D_USE_CACHE_XY, &region,
                                        type, 32);
    if (map == NULL)
        G_fatal_error("Unable to create <%s>", name);
    for (z = 0; z < DEPTHS; z++)
        for (y = 0; y < ROWS; y++)
            for (x = 0; x < COLS; x++)
                Rast3d_put_double(map, x, y, z, cell_value(x, y, z));
    /* A new map can be read before it is closed. */
    errors += check_all_windows(map);
    if (!Rast3d_close(map))
        G_fatal_error("Unable to close <%s>", name);

    /* Open with the same window and with a different one. */
    for (i = 0; i < 2; i++) {
        fill_region(&window, i == 0 ? &same_as_map : &window_cases[0]);
        map = Rast3d_open_cell_old(name, G_mapset(), &window, type,
                                   RASTER3D_USE_CACHE_XY);
        if (map == NULL)
            G_fatal_error("Unable to open <%s>", name);
        /* This is the only read with the window from opening the map. */
        errors +=
            Rast3d_get_double(map, 3, 8, 2) != cell_value(3, i == 0 ? 8 : 4, 2);
        errors += check_all_windows(map);
        errors += check_custom_resampling(map);
        Rast3d_close(map);
    }

    G_remove("grid3", name);

    return errors;
}

int unit_test_window(void)
{
    int sum = 0;

    G_message("\n++ Running raster3d window unit tests ++");

    sum += test_window_type(DCELL_TYPE);
    sum += test_window_type(FCELL_TYPE);

    if (sum > 0)
        G_warning("\n-- raster3d window unit tests failure --");
    else
        G_message("\n-- raster3d window unit tests finished successfully --");

    /* The sum can be a multiple of 256, which would be a zero exit code. */
    return sum > 0;
}
