/****************************************************************************
 *
 * MODULE:    r3.in.pdal
 *
 * AUTHOR(S): Vaclav Petras
 *
 * PURPOSE:   Binning of points into 3D cells
 *
 * SPDX-FileCopyrightText: 2026 Vaclav Petras
 * SPDX-FileCopyrightText: GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 *****************************************************************************/

#include <stdlib.h>

#include <grass/gis.h>
#include <grass/glocale.h>
#include <grass/raster.h>
#include <grass/raster3d.h>

#include "point_binning3d.h"

/* Maximum size of a tile in kilobytes */
#define MAX_TILE_SIZE 32

/* Function computing the output value of one cell from the arrays */
typedef double cell_value_fn(const struct PointBinning3D *binning, size_t cell,
                             size_t column);

/* Allocate zeroed arrays needed to compute the requested outputs
 *
 * The region in the structure needs to be already set. Ends with an error if
 * the arrays do not fit in memory.
 */
void point_binning3d_allocate(struct PointBinning3D *binning,
                              const struct BinningOutputs *outputs)
{
    const RASTER3D_Region *region = &binning->region;
    int use_n = outputs->n || outputs->mean || outputs->proportional_n;
    int use_sum = outputs->sum || outputs->mean || outputs->proportional_sum;
    size_t cell_size =
        (use_n ? sizeof(*binning->n) : 0) + (use_sum ? sizeof(double) : 0);
    size_t column_size =
        (outputs->proportional_n ? sizeof(*binning->column_n) : 0) +
        (outputs->proportional_sum ? sizeof(double) : 0);

    /* Computed as floating point numbers because the number of cells may not
     * fit into an integer type. */
    double n_columns = (double)region->rows * region->cols;
    double n_cells = n_columns * region->depths;
    double size = n_cells * cell_size + n_columns * column_size;

    /* All arrays are in one block, so that the system decides about all the
     * memory at once. This does not use G_calloc() because its error message
     * would not mention the region. */
    binning->memory = NULL;
    if (size < (double)((size_t)-1))
        binning->memory = calloc((size_t)size, 1);
    if (!binning->memory)
        G_fatal_error(_("The 3D region has %.0f cells and needs %.0f MB of"
                        " memory which is not available. Use a smaller extent"
                        " or a coarser resolution."),
                      n_cells, size / 1e6);

    size_t columns = (size_t)region->rows * region->cols;
    size_t cells = columns * region->depths;
    char *next = binning->memory;

    /* The array with the smallest items is the last one, so that all arrays
     * are aligned. */
    binning->sum = NULL;
    if (use_sum) {
        binning->sum = (double *)next;
        next += cells * sizeof(double);
    }
    binning->column_sum = NULL;
    if (outputs->proportional_sum) {
        binning->column_sum = (double *)next;
        next += columns * sizeof(double);
    }
    binning->column_n = NULL;
    if (outputs->proportional_n) {
        binning->column_n = (unsigned long long *)next;
        next += columns * sizeof(*binning->column_n);
    }
    binning->n = use_n ? (unsigned int *)next : NULL;
}

/* Return TRUE if values of points are needed, not only their positions */
int point_binning3d_uses_values(const struct PointBinning3D *binning)
{
    return binning->sum != NULL;
}

/* Return TRUE if the point was added, FALSE if it is outside of the region */
int point_binning3d_add_point(struct PointBinning3D *binning, double x,
                              double y, double z, double value)
{
    const RASTER3D_Region *region = &binning->region;
    double col, row, depth;

    /* Compared as floating point numbers because coordinates far from the
     * region or not a number cannot be converted to integers. */
    Rast3d_location2coord_double(&binning->region, y, x, z, &col, &row, &depth);
    if (!(col >= 0 && col < region->cols && row >= 0 && row < region->rows &&
          depth >= 0 && depth < region->depths))
        return FALSE;

    size_t columns = (size_t)region->rows * region->cols;
    size_t column = (size_t)row * region->cols + (size_t)col;
    size_t cell = (size_t)depth * columns + column;

    if (binning->n)
        binning->n[cell]++;
    if (binning->sum)
        binning->sum[cell] += value;
    if (binning->column_n)
        binning->column_n[column]++;
    if (binning->column_sum)
        binning->column_sum[column] += value;
    return TRUE;
}

static double null_value(void)
{
    double value;

    Rast_set_d_null_value(&value, 1);
    return value;
}

static double cell_n(const struct PointBinning3D *binning, size_t cell,
                     size_t column G_UNUSED)
{
    return binning->n[cell];
}

static double cell_sum(const struct PointBinning3D *binning, size_t cell,
                       size_t column G_UNUSED)
{
    return binning->sum[cell];
}

static double cell_mean(const struct PointBinning3D *binning, size_t cell,
                        size_t column G_UNUSED)
{
    if (!binning->n[cell])
        return null_value();
    return binning->sum[cell] / binning->n[cell];
}

static double cell_proportional_n(const struct PointBinning3D *binning,
                                  size_t cell, size_t column)
{
    if (!binning->column_n[column])
        return null_value();
    return (double)binning->n[cell] / binning->column_n[column];
}

static double cell_proportional_sum(const struct PointBinning3D *binning,
                                    size_t cell, size_t column)
{
    /* A column without points has a zero sum, too. */
    if (binning->column_sum[column] == 0)
        return null_value();
    return binning->sum[cell] / binning->column_sum[column];
}

/* Write one 3D raster map including its history
 *
 * Errors in the library functions are expected to be fatal.
 */
static void write_map(const struct PointBinning3D *binning, const char *name,
                      cell_value_fn *cell_value, const char *source)
{
    RASTER3D_Region region = binning->region;
    struct History history;
    size_t cell = 0;

    RASTER3D_Map *map = Rast3d_open_new_opt_tile_size(
        name, RASTER3D_USE_CACHE_XY, &region, FCELL_TYPE, MAX_TILE_SIZE);
    if (!map)
        G_fatal_error(_("Unable to create 3D raster map <%s>."), name);

    G_message(_("Writing 3D raster map <%s>..."), name);
    for (int depth = 0; depth < region.depths; depth++) {
        size_t column = 0;

        G_percent(depth, region.depths, 5);
        for (int row = 0; row < region.rows; row++) {
            for (int col = 0; col < region.cols; col++) {
                Rast3d_put_double(map, col, row, depth,
                                  cell_value(binning, cell, column));
                cell++;
                column++;
            }
        }
    }
    G_percent(1, 1, 1);

    if (!Rast3d_close(map))
        G_fatal_error(_("Unable to close 3D raster map <%s>."), name);

    /* The history with the command was written when closing the map. */
    if (Rast3d_read_history(name, G_mapset(), &history) == 0) {
        Rast_set_history(&history, HIST_DATSRC_1, source);
        Rast3d_write_history(name, &history);
    }
}

/* Write the requested outputs
 *
 * The source is the name of the input to be recorded in the history.
 */
void point_binning3d_write(const struct PointBinning3D *binning,
                           const struct BinningOutputs *outputs,
                           const char *source)
{
    if (outputs->n)
        write_map(binning, outputs->n, cell_n, source);
    if (outputs->sum)
        write_map(binning, outputs->sum, cell_sum, source);
    if (outputs->mean)
        write_map(binning, outputs->mean, cell_mean, source);
    if (outputs->proportional_n)
        write_map(binning, outputs->proportional_n, cell_proportional_n,
                  source);
    if (outputs->proportional_sum)
        write_map(binning, outputs->proportional_sum, cell_proportional_sum,
                  source);
}

void point_binning3d_free(struct PointBinning3D *binning)
{
    free(binning->memory);
}
