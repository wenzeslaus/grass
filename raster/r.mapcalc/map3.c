#if defined(_OPENMP)
#include <omp.h>
#endif

#include <stdlib.h>
#include <limits.h>
#include <math.h>
#include <string.h>
#include <unistd.h>

#include <grass/gis.h>
#include <grass/raster.h>
#include <grass/raster.h>
#include <grass/raster3d.h>
#include <grass/btree.h>
#include <grass/glocale.h>
#include <grass/calc.h>

#include "mapcalc.h"
#include "globals.h"
#include "globals3.h"

/****************************************************************************/

static void prepare_region_from_maps(expression **, int, int);
RASTER3D_Region current_region3;

void setup_region(void)
{
    Rast3d_init_defaults();
    Rast3d_get_window(&current_region3);

    rows = current_region3.rows;
    columns = current_region3.cols;
    depths = current_region3.depths;
    calc_init(columns);
}

/****************************************************************************/

/* The library turns the mask off for the maps which are opened here, so the
 * threads do not read the mask, which is one open map for all of them. */
int disable_omp_on_mask(int threads)
{
    return threads;
}

/****************************************************************************/

typedef struct map {
    const char *name;
    const char *mapset;
    int have_cats;
    int have_colors;
    int min_row, max_row;
    void *handle;
    int fd;
    struct Categories cats;
    struct Colors colors;
    BTREE btree;
    int cache_code;
    int thread_num;
    /* Values of one row, allocated for the modifiers which need them */
    DCELL *values;
    CELL *cells;
    unsigned char *red, *grn, *blu, *set;
} map;

/****************************************************************************/

static map *maps;
static int num_maps;
static int max_maps;

static void **omaps;
static int num_omaps;
static int max_omaps;

static int min_row = INT_MAX;
static int max_row = -INT_MAX;
static int min_col = INT_MAX;
static int max_col = -INT_MAX;

/* Blocks of rows which the threads compute */
static struct {
    int rows, depths;
    /* Offsets in the neighborhood modifiers of all maps */
    int min_row, max_row, min_depth, max_depth;
} blocks = {1, 1, 0, 0, 0, 0};

/****************************************************************************/

static int count_threads(void)
{
#if defined(_OPENMP)
    return omp_get_max_threads();
#else
    return 1;
#endif
}

/* Get the region and the size of the tiles of a map. */
static void get_tiles(const char *name, const char *mapset,
                      RASTER3D_Region *region, int *tile_rows, int *tile_depths)
{
    int tile_cols;
    RASTER3D_Map *handle =
        Rast3d_open_cell_old(name, mapset, &current_region3,
                             RASTER3D_TILE_SAME_AS_FILE, RASTER3D_NO_CACHE);

    if (!handle)
        G_fatal_error(_("Unable to open raster map <%s>"), name);

    Rast3d_get_region_struct_map(handle, region);
    Rast3d_get_tile_dimensions_map(handle, &tile_cols, tile_rows, tile_depths);
    Rast3d_close(handle);
}

/* Set the size of the blocks.
 *
 * One thread computes one row at a time. With more threads, a block has the
 * size of a tile of the first map in rows and depths, so that threads rarely
 * read the same tile. When the cells of the region are larger than the
 * cells of the map, the block has fewer rows and depths. */
void setup_blocks(expression **map_list, int num_maps, int *block_rows,
                  int *block_depths)
{
    int i;
    int tile_cols;
    const char *mapset = NULL;

    if (count_threads() > 1) {
        Rast3d_get_tile_dimension(&tile_cols, &blocks.rows, &blocks.depths);
        if (num_maps > 0)
            mapset = G_find_raster3d(map_list[0]->data.map.name, "");
        if (mapset) {
            RASTER3D_Region region;

            get_tiles(map_list[0]->data.map.name, mapset, &region, &blocks.rows,
                      &blocks.depths);
            if (region.ns_res < current_region3.ns_res)
                blocks.rows =
                    ceil(blocks.rows * region.ns_res / current_region3.ns_res);
            if (region.tb_res < current_region3.tb_res)
                blocks.depths = ceil(blocks.depths * region.tb_res /
                                     current_region3.tb_res);
        }
        blocks.rows = MIN(blocks.rows, rows);
        blocks.depths = MIN(blocks.depths, depths);
        for (i = 0; i < num_maps; i++) {
            const expr_data_map *m = &map_list[i]->data.map;

            blocks.min_row = MIN(blocks.min_row, m->row);
            blocks.max_row = MAX(blocks.max_row, m->row);
            blocks.min_depth = MIN(blocks.min_depth, m->depth);
            blocks.max_depth = MAX(blocks.max_depth, m->depth);
        }
    }
    *block_rows = blocks.rows;
    *block_depths = blocks.depths;
}

/* Get the largest number of tiles which a block needs along one axis.
 *
 * Cell i of the region is at origin + (i + 0.5) * step in cells of the map. */
static int count_tiles(int cells, int block, int min_offset, int max_offset,
                       double origin, double step, int map_cells, int tile)
{
    int start;
    int count = 1;

    for (start = 0; start < cells; start += block) {
        int first = MAX(start + min_offset, 0);
        int last = MIN(start + block + max_offset, cells) - 1;
        double first_cell = MAX(origin + (first + 0.5) * step, 0);
        double last_cell = MIN(origin + (last + 0.5) * step, map_cells - 1);

        if (first_cell <= last_cell)
            count =
                MAX(count, (int)last_cell / tile - (int)first_cell / tile + 1);
    }
    return count;
}

/* Get the size of the tile cache of an input map.
 *
 * With more threads, each of them has its own cache, which holds only the tiles
 * for one block. */
static int get_cache_code(const char *name, const char *mapset)
{
    RASTER3D_Region region;
    const RASTER3D_Region *window = &current_region3;
    int tile_rows, tile_depths, count;

    if (count_threads() == 1)
        return RASTER3D_USE_CACHE_DEFAULT;

    get_tiles(name, mapset, &region, &tile_rows, &tile_depths);
    count = count_tiles(rows, blocks.rows, blocks.min_row, blocks.max_row,
                        (region.north - window->north) / region.ns_res,
                        window->ns_res / region.ns_res, region.rows, tile_rows);
    count *=
        count_tiles(depths, blocks.depths, blocks.min_depth, blocks.max_depth,
                    (window->bottom - region.bottom) / region.tb_res,
                    window->tb_res / region.tb_res, region.depths, tile_depths);
    /* A block covers all columns, so the cache holds this number of rows of
     * tiles. */
    return Rast3d_cache_size_encode(RASTER3D_USE_CACHE_X, count);
}

/****************************************************************************/

static void read_row(map *m, void *buf, int type, int depth, int row)
{
    int i;
    CELL *cells = buf;

    if (type != CELL_TYPE) {
        Rast3d_get_block_window(m->handle, 0, row, depth, columns, 1, 1, buf,
                                type);
        return;
    }

    /* 3D raster maps store integers as double */
    Rast3d_get_block_window(m->handle, 0, row, depth, columns, 1, 1, m->values,
                            DCELL_TYPE);
    for (i = 0; i < columns; i++) {
        if (IS_NULL_D(&m->values[i]))
            SET_NULL_C(&cells[i]);
        else
            cells[i] = (CELL)m->values[i];
    }
}

static void write_row(void *handle, const char *buf, int type, int depth,
                      int row)
{
    static DCELL *row_buffer;
    int i;
    const void *values = buf;

    if (type == CELL_TYPE) {
        if (!row_buffer)
            row_buffer = G_malloc(columns * sizeof(DCELL));
        for (i = 0; i < columns; i++) {
            if (IS_NULL_C(&((CELL *)buf)[i]))
                SET_NULL_D(&row_buffer[i]);
            else
                row_buffer[i] = ((CELL *)buf)[i];
        }
        values = row_buffer;
        type = DCELL_TYPE;
    }

    if (!Rast3d_put_row(handle, row, depth, values, type))
        G_fatal_error(_("Error writing data"));
}

/****************************************************************************/

static int compare_ints(const void *a, const void *b)
{
    return *(const int *)a - *(const int *)b;
}

static void allocate_values(map *m)
{
    if (!m->values)
        m->values = G_malloc(columns * sizeof(DCELL));
}

static void init_colors(map *m)
{
    if (Rast3d_read_colors((char *)m->name, (char *)m->mapset, &m->colors) < 0)
        G_fatal_error(_("Unable to read color file for raster map <%s@%s>"),
                      m->name, m->mapset);

    allocate_values(m);
    m->red = G_malloc(columns);
    m->grn = G_malloc(columns);
    m->blu = G_malloc(columns);
    m->set = G_malloc(columns);
    m->have_colors = 1;
}

static void init_cats(map *m)
{
    if (Rast3d_read_cats((char *)m->name, (char *)m->mapset, &m->cats) < 0)
        G_fatal_error(_("Unable to read category file of raster map <%s@%s>"),
                      m->name, m->mapset);

    if (!btree_create(&m->btree, compare_ints, 1))
        G_fatal_error(_("Unable to create btree for raster map <%s@%s>"),
                      m->name, m->mapset);

    allocate_values(m);
    m->cells = G_malloc(columns * sizeof(CELL));
    m->have_cats = 1;
}

static void translate_from_colors(map *m, DCELL *rast, CELL *cell, int ncols,
                                  int mod)
{
    const unsigned char *red = m->red;
    const unsigned char *grn = m->grn;
    const unsigned char *blu = m->blu;
    int i;

    Rast_lookup_d_colors(rast, m->red, m->grn, m->blu, m->set, ncols,
                         &m->colors);

    switch (mod) {
    case 'r':
        for (i = 0; i < ncols; i++)
            cell[i] = red[i];
        break;
    case 'g':
        for (i = 0; i < ncols; i++)
            cell[i] = grn[i];
        break;
    case 'b':
        for (i = 0; i < ncols; i++)
            cell[i] = blu[i];
        break;
    case '#': /* grey (backwards compatible) */
        /* old weightings: R=0.177, G=0.813, B=0.011 */
        for (i = 0; i < ncols; i++)
            cell[i] = (181 * red[i] + 833 * grn[i] + 11 * blu[i] + 512) / 1024;
        break;
    case 'y': /* grey (NTSC) */
        /* NTSC weightings: R=0.299, G=0.587, B=0.114 */
        for (i = 0; i < ncols; i++)
            cell[i] = (306 * red[i] + 601 * grn[i] + 117 * blu[i] + 512) / 1024;
        break;
    case 'i': /* grey (equal weight) */
        for (i = 0; i < ncols; i++)
            cell[i] = (red[i] + grn[i] + blu[i]) / 3;
        break;
    case 'M':
    case '@':
    default:
        G_fatal_error(_("Invalid map modifier: '%c'"), mod);
        break;
    }
}

/* convert cell values to double based on the values in the
 * category file.
 *
 * This requires performing sscanf() of the category label
 * and only do it for new categories. Must maintain
 * some kind of maps of already scanned values.
 *
 * This maps is a hybrid tree, where the data in each node
 * of the tree is an array of, for example, 64 values, and
 * the key of the tree is the category represented by the
 * first index of the data
 *
 * To speed things up a little, use shifts instead of divide or multiply
 * to compute the key and the index
 *
 * This uses the BTREE library to manage the tree itself
 * btree structure must already be initialized
 * pcats structure must already contain category labels
 */

#define SHIFT 6
#define NCATS (1 << SHIFT)

static void translate_from_cats(map *m, CELL *cell, DCELL *xcell, int ncols)
{
    struct Categories *pcats;
    BTREE *btree;
    int i = 0, idx = 0;
    CELL cat, key;
    double vbuf[1 << SHIFT];
    double *values;
    void *ptr;
    char *label;

    btree = &m->btree;
    pcats = &m->cats;

    for (; ncols-- > 0; cell++, xcell++) {
        cat = *cell;
        if (IS_NULL_C(cell)) {
            SET_NULL_D(xcell);
            continue;
        }

        /* compute key as cat/NCATS * NCATS, adjusting down for negatives
         * and idx so that key+idx == cat
         */
        if (cat < 0)
            key = -(((-cat - 1) >> SHIFT) << SHIFT) - NCATS;
        else
            key = (cat >> SHIFT) << SHIFT;
        idx = cat - key;

        /* If key not already in the tree, sscanf() all cats for this key
         * and put them into the tree
         */
        if (!btree_find(btree, &key, &ptr)) {
            values = vbuf;
            int cat = i + key;

            for (i = 0; i < NCATS; i++) {
                if ((label = Rast_get_c_cat((CELL *)&cat, pcats)) == NULL ||
                    sscanf(label, "%lf", values) != 1)
                    SET_NULL_D(values);
                values++;
            }

            values = vbuf;
            btree_update(btree, &key, sizeof(key), vbuf, sizeof(vbuf));
        }
        else
            values = ptr;

        /* and finally lookup the translated value */
        if (IS_NULL_D(&values[idx]))
            SET_NULL_D(xcell);
        else
            *xcell = values[idx];
    }
}

static void setup_map(map *m G_UNUSED)
{
}

static void read_map(map *m, void *buf, int res_type, int depth, int row,
                     int col)
{
    CELL *ibuf = buf;
    FCELL *fbuf = buf;
    DCELL *dbuf = buf;

    if (row < 0 || row >= rows || depth < 0 || depth >= depths) {
        int i;

        switch (res_type) {
        case CELL_TYPE:
            for (i = 0; i < columns; i++)
                SET_NULL_C(&ibuf[i]);
            break;
        case FCELL_TYPE:
            for (i = 0; i < columns; i++)
                SET_NULL_F(&fbuf[i]);
            break;
        case DCELL_TYPE:
            for (i = 0; i < columns; i++)
                SET_NULL_D(&dbuf[i]);
            break;
        default:
            G_fatal_error(_("Unknown type: %d"), res_type);
            break;
        }

        return;
    }

    read_row(m, buf, res_type, depth, row);

    if (col)
        column_shift(buf, res_type, col);
}

static void close_map(map *m)
{
    if (!m->handle)
        return;

    if (!Rast3d_close(m->handle))
        G_fatal_error(_("Unable to close raster map <%s@%s>"), m->name,
                      m->mapset);

    if (m->have_cats) {
        btree_free(&m->btree);
        Rast_free_cats(&m->cats);
        G_free(m->cells);
        m->have_cats = 0;
    }

    if (m->have_colors) {
        Rast_free_colors(&m->colors);
        G_free(m->red);
        G_free(m->grn);
        G_free(m->blu);
        G_free(m->set);
        m->have_colors = 0;
    }

    G_free(m->values);
    m->values = NULL;
}

/****************************************************************************/

int map_type(const char *name, int mod)
{
    const char *mapset;
    char *tmpname;
    int result;

    switch (mod) {
    case 'M':
        tmpname = G_store((char *)name);
        mapset = G_find_raster3d(tmpname, "");
        if (mapset) {
            void *handle;

            setup_region(); /* TODO: setup_region should be called by evaluate()
                               ? */
            handle = Rast3d_open_cell_old(tmpname, mapset, &current_region3,
                                          RASTER3D_TILE_SAME_AS_FILE,
                                          RASTER3D_NO_CACHE);
            result = (Rast3d_file_type_map(handle) == FCELL_TYPE) ? FCELL_TYPE
                                                                  : DCELL_TYPE;
            Rast3d_close(handle);
        }
        else
            result = -1;
        G_free(tmpname);
        return result;
    case '@':
        return DCELL_TYPE;
    case 'r':
    case 'g':
    case 'b':
    case '#':
    case 'y':
    case 'i':
        return CELL_TYPE;
    default:
        G_fatal_error(_("Invalid map modifier: '%c'"), mod);
        return -1;
    }
}

int open_map(const char *name, int mod, int row, int col, int thread_num)
{
    int i;
    const char *mapset;
    char *tmpname;
    int use_cats = 0;
    int use_colors = 0;
    int cache_code = 0; /* 0 until a thread has opened the map */
    map *m;

    if (row < min_row)
        min_row = row;
    if (row > max_row)
        max_row = row;
    if (col < min_col)
        min_col = col;
    if (col > max_col)
        max_col = col;

    tmpname = G_store((char *)name);
    mapset = G_find_raster3d(tmpname, "");
    G_free(tmpname);

    if (!mapset)
        G_fatal_error("open_map: map [%s] not found", name);

    switch (mod) {
    case 'M':
        break;
    case '@':
        use_cats = 1;
        break;
    case 'r':
    case 'g':
    case 'b':
    case '#':
    case 'y':
    case 'i':
        use_colors = 1;
        break;
    default:
        G_fatal_error(_("Invalid map modifier: '%c'"), mod);
        break;
    }

    for (i = 0; i < num_maps; i++) {
        m = &maps[i];

        if (strcmp(m->name, name) != 0 || strcmp(m->mapset, mapset) != 0)
            continue;

        /* Each thread reads the map from its own open map. */
        cache_code = m->cache_code;
        if (m->thread_num != thread_num)
            continue;

        if (row < m->min_row)
            m->min_row = row;
        if (row > m->max_row)
            m->max_row = row;

        if (use_cats && !m->have_cats)
            init_cats(m);

        if (use_colors && !m->have_colors)
            init_colors(m);

        return i;
    }

    if (num_maps >= max_maps) {
        max_maps += 10;
        maps = G_realloc(maps, max_maps * sizeof(map));
    }

    m = &maps[num_maps];

    m->name = name;
    m->mapset = mapset;
    m->have_cats = 0;
    m->have_colors = 0;
    m->min_row = row;
    m->max_row = row;
    m->cache_code = cache_code ? cache_code : get_cache_code(name, mapset);
    m->thread_num = thread_num;
    m->values = NULL;

    if (use_cats)
        init_cats(m);
    if (use_colors)
        init_colors(m);

    m->handle =
        Rast3d_open_cell_old((char *)name, (char *)mapset, &current_region3,
                             DCELL_TYPE, m->cache_code);

    if (!m->handle)
        G_fatal_error(_("Unable to open raster map <%s>"), name);

    return num_maps++;
}

void setup_maps(void)
{
    int i;

    /* We need to reduce the number of worker threads to one, to
     * avoid that several threads access a single open map for reading
     * at the same time, which is not safe in the raster3d library.
     * */
    putenv("WORKERS=0");

    for (i = 0; i < num_maps; i++)
        setup_map(&maps[i]);
}

void get_map_row(int idx, int mod, int depth, int row, int col, void *buf,
                 int res_type)
{
    map *m = &maps[idx];

    switch (mod) {
    case 'M':
        read_map(m, buf, res_type, depth, row, col);
        break;
    case '@':
        read_map(m, m->cells, CELL_TYPE, depth, row, col);
        translate_from_cats(m, m->cells, buf, columns);
        break;
    case 'r':
    case 'g':
    case 'b':
    case '#':
    case 'y':
    case 'i':
        read_map(m, m->values, DCELL_TYPE, depth, row, col);
        translate_from_colors(m, m->values, buf, columns, mod);
        break;
    default:
        G_fatal_error(_("Invalid map modifier: '%c'"), mod);
        break;
    }
}

void close_maps(void)
{
    int i;

    for (i = 0; i < num_maps; i++)
        close_map(&maps[i]);

    num_maps = 0;
}

void list_maps(FILE *fp, const char *sep)
{
    int i;

    for (i = 0; i < num_maps; i++) {
        const struct map *m = &maps[i];

        if (m->thread_num != 0)
            continue;
        fprintf(fp, "%s%s@%s", i ? sep : "", m->name, m->mapset);
    }
}

/****************************************************************************/

int check_output_map(const char *name)
{
    return !!G_find_raster3d(name, G_mapset());
}

int open_output_map(const char *name, int res_type)
{
    void *handle;

    Rast3d_set_file_type(res_type == FCELL_TYPE ? FCELL_TYPE : DCELL_TYPE);

    handle = Rast3d_open_new_opt_tile_size(
        (char *)name, RASTER3D_USE_CACHE_XYZ, &current_region3,
        res_type == FCELL_TYPE ? FCELL_TYPE : DCELL_TYPE, 32);

    if (!handle)
        G_fatal_error(_("Unable to create raster map <%s>"), name);

    if (num_omaps >= max_omaps) {
        max_omaps += 10;
        omaps = G_realloc(omaps, max_omaps * sizeof(void *));
    }

    omaps[num_omaps] = handle;

    return num_omaps++;
}

void put_map_row(int fd, void *buf, int res_type, int depth, int row)
{
    write_row(omaps[fd], buf, res_type, depth, row);
}

void close_output_map(int fd)
{
    void *handle = omaps[fd];

    if (!Rast3d_close(handle))
        G_fatal_error(_("Unable to close output raster map"));
}

void unopen_output_map(int fd)
{
    close_output_map(fd);
}

/****************************************************************************/

void copy_cats(const char *dst, int idx)
{
    const map *m = &maps[idx];
    struct Categories cats;

    if (Rast3d_read_cats((char *)m->name, (char *)m->mapset, &cats) < 0)
        return;

    Rast3d_write_cats((char *)dst, &cats);
    Rast_free_cats(&cats);
}

void copy_colors(const char *dst, int idx)
{
    const map *m = &maps[idx];
    struct Colors colr;

    if (Rast3d_read_colors((char *)m->name, (char *)m->mapset, &colr) <= 0)
        return;

    Rast3d_write_colors((char *)dst, G_mapset(), &colr);
    Rast_free_colors(&colr);
}

void copy_history(const char *dst G_UNUSED, int idx G_UNUSED)
{
}

void create_history(const char *dst G_UNUSED, expression *e G_UNUSED)
{
}

/****************************************************************************/

void prepare_region_from_maps_union(expression **map_list, int num_maps)
{
    prepare_region_from_maps(map_list, 1, num_maps);
}

void prepare_region_from_maps_intersect(expression **map_list, int num_maps)
{
    prepare_region_from_maps(map_list, 2, num_maps);
}

void prepare_region_from_maps(expression **map_list, int type, int num_maps)
{
    /* \brief Setup the computational region from all 3d raster maps
     *
     * This function computes the disjoint union or intersection extent
     * that is covered by all 3d raster maps and sets the smallest
     * resolution that it can find.
     *
     * TODO: Must be implemented
     */

    G_fatal_error("Union or intersection of regions is not implemented");

    int first = 0;
    struct Cell_head window, temp_window;
    int i;
    const char *mapset;

    for (i = 0; i < num_maps; i++) {
        expression *e = map_list[i];

        char rast_name[GNAME_MAX];

        strcpy(rast_name, e->data.map.name);
        mapset = G_find_raster2(rast_name, "");

        if (!mapset)
            G_fatal_error(_("Raster map <%s> not found"), rast_name);

        G_debug(1, "Setting region from raster map: %s@%s", rast_name, mapset);

        Rast_get_cellhd(rast_name, mapset, &temp_window);

        if (!first) {
            window = temp_window;
            first = 1;
        }
        else {
            if (type == 1) {
                /* Union: find the largest extent */
                window.north = (window.north > temp_window.north)
                                   ? window.north
                                   : temp_window.north;
                window.south = (window.south < temp_window.south)
                                   ? window.south
                                   : temp_window.south;
                window.east = (window.east > temp_window.east)
                                  ? window.east
                                  : temp_window.east;
                window.west = (window.west < temp_window.west)
                                  ? window.west
                                  : temp_window.west;
            }
            else {
                /* Intersect: Find the smallest extent */
                window.north = (window.north < temp_window.north)
                                   ? window.north
                                   : temp_window.north;
                window.south = (window.south > temp_window.south)
                                   ? window.south
                                   : temp_window.south;
                window.east = (window.east < temp_window.east)
                                  ? window.east
                                  : temp_window.east;
                window.west = (window.west > temp_window.west)
                                  ? window.west
                                  : temp_window.west;
            }
            /* Find the smallest resolution */
            window.ns_res = (window.ns_res < temp_window.ns_res)
                                ? window.ns_res
                                : temp_window.ns_res;
            window.ew_res = (window.ew_res < temp_window.ew_res)
                                ? window.ew_res
                                : temp_window.ew_res;
        }
    }

    /* Set the region only if a map was found in the expression */
    if (first == 1) {
        G_adjust_Cell_head3(&window, 0, 0, 0);
        G_debug(1, "Region was set to n %g s %g e %g w %g ns_res %g ew_res %g",
                window.north, window.south, window.east, window.west,
                window.ns_res, window.ew_res);
        G_put_window(&window);
    }
}

/****************************************************************************/
