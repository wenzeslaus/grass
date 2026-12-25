/****************************************************************************
 *
 * MODULE:       r3.neighbors
 *
 * AUTHOR(S):    Original author
 *               Soeren Gebbert soerengebbert <at> googlemail <dot> co
 *               with code from r.series and r.neighbors for parameter menu
 *               handling
 *
 * PURPOSE:      Makes each voxel value a function of the values assigned to the
 *               voxels around it, and stores new voxel values in an output 3D
 *               raster map
 *
 * SPDX-FileCopyrightText: 2013 GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 *****************************************************************************/

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <grass/raster3d.h>
#include <grass/stats.h>
#include <grass/gis.h>
#include <grass/raster.h>
#include <grass/glocale.h>

/* Approximate number of cells in all depths of the input buffer. The rows of
   the region are computed in bands which are small enough for that. */
#define BUFFER_CELLS (3 << 18)

int nx, ny, nz;             /* Number of cells in x, y and z direction */
int x_size, y_size, z_size; /* The size of the moving window in x,
                               y and z direction */

struct menu {
    stat_func *method; /* routine to compute new value */
    char *name;        /* method name */
    char *text;        /* menu display - full description */
} menu[] = {
    {c_ave, "average", "average value"},
    {c_median, "median", "median value"},
    {c_mode, "mode", "most frequently occurring value"},
    {c_min, "minimum", "lowest value"},
    {c_max, "maximum", "highest value"},
    {c_range, "range", "range value"},
    {c_stddev, "stddev", "standard deviation"},
    {c_sum, "sum", "sum of values"},
    {c_count, "count", "count of non-NULL values"},
    {c_var, "variance", "statistical variance"},
    {c_divr, "diversity", "number of different values"},
    {c_intr, "interspersion", "number of values different than center value"},
    {c_quart1, "quart1", "first quartile"},
    {c_quart3, "quart3", "third quartile"},
    {c_perc90, "perc90", "ninetieth percentile"},
    {c_quant, "quantile", "arbitrary quantile"},
    {NULL, NULL, NULL}};

/* ************************************************************************* */

static char *build_method_list(void)
{
    char *buf = G_malloc(1024);
    char *p = buf;
    int i;

    for (i = 0; menu[i].name; i++) {
        char *q;

        if (i)
            *p++ = ',';
        for (q = menu[i].name; *q; p++, q++)
            *p = *q;
    }
    *p = '\0';

    return buf;
}

/* ************************************************************************* */

static int find_method(const char *method_name)
{
    int i;

    for (i = 0; menu[i].name; i++)
        if (strcmp(menu[i].name, method_name) == 0)
            return i;

    G_fatal_error(_("Unknown method <%s>"), method_name);

    return -1;
}

/* ************************************************************************* */

typedef struct {
    struct Option *input, *output, *window, *method, *quantile, *nprocs;
} paramType;

paramType param;

static void set_params(void)
{
    param.input = G_define_standard_option(G_OPT_R3_INPUT);

    param.output = G_define_standard_option(G_OPT_R3_OUTPUT);

    param.method = G_define_option();
    param.method->key = "method";
    param.method->type = TYPE_STRING;
    param.method->required = YES;
    param.method->options = build_method_list();
    param.method->description = _("Aggregate operation");
    param.method->multiple = NO;

    param.quantile = G_define_option();
    param.quantile->key = "quantile";
    param.quantile->type = TYPE_DOUBLE;
    param.quantile->required = NO;
    param.quantile->description =
        _("Quantile to calculate for method=quantile");
    param.quantile->options = "0.0-1.0";
    param.quantile->multiple = NO;

    param.window = G_define_option();
    param.window->key = "window";
    param.window->type = TYPE_INTEGER;
    param.window->required = YES;
    param.window->key_desc = "x,y,z";
    param.window->description =
        _("The size of the window in x, y and z direction,"
          " values must be odd integer numbers, eg: 3,3,3");

    param.nprocs = G_define_standard_option(G_OPT_M_NPROCS);
}

/* ************************************************************************* */

/* Input cells of the depths in the moving window for one band of rows.

   A depth z is stored at the position z % depths, so a newly read depth
   replaces the one which is not needed anymore. */
struct input_buffer {
    DCELL *cells;
    int depths;            /* Number of depths in the buffer */
    int first_row;         /* Row of the region which is first in the buffer */
    size_t cells_in_depth; /* Number of cells stored for each depth */
};

static DCELL *buffer_row(const struct input_buffer *buffer, int y, int z)
{
    return buffer->cells + (z % buffer->depths) * buffer->cells_in_depth +
           (size_t)(y - buffer->first_row) * nx;
}

/* ************************************************************************* */

/* Get the part of the window which is inside of the region in one direction,
   from start to the cell before end */
static void window_range(int center, int window_size, int num_cells, int *start,
                         int *end)
{
    *start = center - window_size / 2;
    *end = *start + window_size;

    if (*start < 0)
        *start = 0;

    if (*end > num_cells)
        *end = num_cells;
}

/* ************************************************************************* */

static void read_depth(RASTER3D_Map *map, const struct input_buffer *buffer,
                       int z, int end_row)
{
    int x, y;

    for (y = buffer->first_row; y < end_row; y++) {
        DCELL *row = buffer_row(buffer, y, z);

        for (x = 0; x < nx; x++)
            row[x] = Rast3d_get_double(map, x, y, z);
    }
}

/* ************************************************************************* */

static void write_depth(RASTER3D_Map *map, const DCELL *values, int z,
                        int start_row, int end_row)
{
    int x, y;

    for (y = start_row; y < end_row; y++)
        for (x = 0; x < nx; x++)
            Rast3d_put_double(map, x, y, z, *values++);
}

/* ************************************************************************* */

/* Get the non-null values in columns from start to the one before end.
   The result of a sum depends on the order of the values, which is by depth,
   row, and column. */
static int gather_values(const DCELL **rows, int num_rows, int start, int end,
                         DCELL *values)
{
    int i, x;
    int n = 0;

    for (i = 0; i < num_rows; i++) {
        for (x = start; x < end; x++) {
            if (Rast_is_d_null_value(&rows[i][x]))
                continue;

            values[n] = rows[i][x];
            n++;
        }
    }
    return n;
}

/* ************************************************************************* */

/* Move the value of the center cell to the middle of the values, where c_intr()
   expects it. Without nulls and cells outside of the region, it can be at
   another position. The order of the other values does not matter for
   c_intr(). */
static void move_to_middle(DCELL center, DCELL *values, int n)
{
    int i = 0;

    while (values[i] != center)
        i++;
    values[i] = values[n / 2];
    values[n / 2] = center;
}

/* ************************************************************************* */

/* Compute one row of the output.

   The arrays rows and values are a work space for the rows and for the values
   in the window. */
static void compute_row(const struct input_buffer *buffer, int y, int z,
                        stat_func *method_fn, const double *quantile,
                        const DCELL **rows, DCELL *values, DCELL *result)
{
    int start_x, end_x, start_y, end_y, start_z, end_z;
    int i, j, x;
    int num_rows = 0;
    const DCELL *center_row = buffer_row(buffer, y, z);
    const bool needs_center = method_fn == c_intr;

    window_range(z, z_size, nz, &start_z, &end_z);
    window_range(y, y_size, ny, &start_y, &end_y);

    for (i = start_z; i < end_z; i++)
        for (j = start_y; j < end_y; j++)
            rows[num_rows++] = buffer_row(buffer, j, i);

    for (x = 0; x < nx; x++) {
        if (needs_center && Rast_is_d_null_value(&center_row[x])) {
            Rast_set_d_null_value(&result[x], 1);
            continue;
        }

        window_range(x, x_size, nx, &start_x, &end_x);

        int n = gather_values(rows, num_rows, start_x, end_x, values);

        if (needs_center)
            move_to_middle(center_row[x], values, n);

        if (n > 0)
            (*method_fn)(&result[x], values, n, quantile);
        else
            Rast_set_d_null_value(&result[x], 1);
    }
}

/* ************************************************************************* */

int main(int argc, char **argv)
{
    RASTER3D_Map *input;
    RASTER3D_Map *output;
    RASTER3D_Region region;
    struct GModule *module;
    stat_func *method_fn;
    double quantile;
    int y, z;

    /* Initialize GRASS */
    G_gisinit(argv[0]);

    module = G_define_module();
    G_add_keyword(_("raster3d"));
    G_add_keyword(_("algebra"));
    G_add_keyword(_("voxel"));
    G_add_keyword(_("statistics"));
    G_add_keyword(_("aggregation"));
    G_add_keyword(_("neighbor"));
    G_add_keyword(_("focal statistics"));
    G_add_keyword(_("filter"));
    G_add_keyword(_("parallel"));

    module->description =
        _("Makes each voxel value a "
          "function of the values assigned to the voxels "
          "around it, and stores new voxel values in an output 3D raster map");

    /* Get parameters from user */
    set_params();

    if (G_parser(argc, argv))
        exit(EXIT_FAILURE);

    int threads = G_set_omp_num_threads(param.nprocs);

    if (NULL == G_find_raster3d(param.input->answer, ""))
        Rast3d_fatal_error(_("3D raster map <%s> not found"),
                           param.input->answer);

    Rast3d_init_defaults();
    Rast3d_get_window(&region);

    nx = region.cols;
    ny = region.rows;
    nz = region.depths;

    /* Size of the moving window */
    x_size = atoi(param.window->answers[0]);
    y_size = atoi(param.window->answers[1]);
    z_size = atoi(param.window->answers[2]);

    if (x_size < 1 || y_size < 1 || z_size < 1)
        G_fatal_error(_("The size of the window must be at least 1 in each "
                        "direction"));

    /* Set the computation method */
    method_fn = menu[find_method(param.method->answer)].method;

    if (param.quantile->answer)
        quantile = atof(param.quantile->answer);
    else
        quantile = 0.0;

    input = Rast3d_open_cell_old(
        param.input->answer, G_find_raster3d(param.input->answer, ""), &region,
        RASTER3D_TILE_SAME_AS_FILE, RASTER3D_USE_CACHE_DEFAULT);

    if (input == NULL)
        Rast3d_fatal_error(_("Unable to open 3D raster map <%s>"),
                           param.input->answer);

    output = Rast3d_open_new_opt_tile_size(
        param.output->answer, RASTER3D_USE_CACHE_X, &region, DCELL_TYPE, 32);

    if (output == NULL)
        Rast3d_fatal_error(_("Unable to open 3D raster map <%s>"),
                           param.output->answer);

    Rast3d_min_unlocked(output, RASTER3D_USE_CACHE_X);
    Rast3d_autolock_on(output);
    Rast3d_unlock_all(output);

    /* The part of the window which can be inside of the region */
    int window_rows = MIN(y_size, ny);
    int window_depths = MIN(z_size, nz);
    size_t rows_in_window = (size_t)window_rows * window_depths;
    size_t cells_in_window = rows_in_window * MIN(x_size, nx);

    /* Bands need the rows of the window around them, too. With at least as
       many rows as the window has, no row is read more than twice. */
    int band_rows =
        MIN(MAX(BUFFER_CELLS / window_depths / nx, window_rows), ny);

    struct input_buffer buffer;

    /* One more depth is read while the threads compute. */
    buffer.depths = MIN(window_depths + 1, nz);
    buffer.cells_in_depth = (size_t)MIN(band_rows + window_rows - 1, ny) * nx;
    buffer.cells =
        G_malloc(buffer.depths * buffer.cells_in_depth * sizeof(DCELL));

    /* Output of a band in the current depth and in the previous one, which is
       written while the threads compute the current one */
    size_t cells_in_band = (size_t)band_rows * nx;
    DCELL *results = G_malloc(2 * cells_in_band * sizeof(DCELL));

    int num_bands = (ny + band_rows - 1) / band_rows;
    int band;

    for (band = 0; band < num_bands; band++) {
        int start_y = band * band_rows;
        int end_y = MIN(start_y + band_rows, ny);
        int num_read = 0; /* Number of depths which were read */
        int end_row, end_z, unused;

        window_range(start_y, y_size, ny, &buffer.first_row, &unused);
        window_range(end_y - 1, y_size, ny, &unused, &end_row);

        for (z = 0; z < nz; z++) {
            G_percent((long)band * nz + z, (long)num_bands * nz, 1);

            window_range(z, z_size, nz, &unused, &end_z);
            for (; num_read < end_z; num_read++)
                read_depth(input, &buffer, num_read, end_row);

            DCELL *result = results + (z % 2) * cells_in_band;
            const DCELL *previous = results + ((z + 1) % 2) * cells_in_band;
            int read_ahead = num_read < nz;

            /* The 3D raster library is not thread safe, so only the main thread
               reads and writes. It joins the other threads after that. */
#pragma omp parallel private(y) if (threads > 1)
            {
#pragma omp master
                {
                    if (z > 0)
                        write_depth(output, previous, z - 1, start_y, end_y);
                    if (read_ahead)
                        read_depth(input, &buffer, num_read, end_row);
                }

                const DCELL **rows = G_malloc(rows_in_window * sizeof(DCELL *));
                DCELL *values = G_malloc(cells_in_window * sizeof(DCELL));

#pragma omp for schedule(dynamic)
                for (y = start_y; y < end_y; y++)
                    compute_row(&buffer, y, z, method_fn, &quantile, rows,
                                values, result + (size_t)(y - start_y) * nx);

                G_free(rows);
                G_free(values);
            }

            num_read += read_ahead;
        }
        write_depth(output, results + ((nz - 1) % 2) * cells_in_band, nz - 1,
                    start_y, end_y);
    }
    G_percent(1, 1, 1);

    G_free(buffer.cells);
    G_free(results);

    if (!Rast3d_flush_all_tiles(output))
        G_fatal_error(_("Error flushing tiles"));

    Rast3d_autolock_off(output);
    Rast3d_unlock_all(output);

    Rast3d_close(input);
    Rast3d_close(output);

    return 0;
}
