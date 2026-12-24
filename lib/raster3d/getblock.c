#include <grass/raster.h>
#include "raster3d_intern.h"

/*---------------------------------------------------------------------------*/

/*!
 * \brief Read a block of cells in region coordinates
 *
 * Copies the cells contained in the block (cube) with vertices
 * <em>(x0, y0, z0)</em> and <em>(x0 + nx - 1, y0 + ny - 1, z0 + nz - 1)</em>
 * into <em>block</em>. The cell-values in <em>block</em> are of <em>type</em>.
 * They are ordered by depths, rows, and columns, with columns changing fastest.
 *
 * The coordinates are region-coordinates, i.e., coordinates in the cube of
 * data in the file, as in <em>Rast3d_get_value_region()</em>. The window of
 * <em>map</em> is not used. Cells outside of the region of <em>map</em> are
 * NULL-values. Use <em>Rast3d_get_block_window()</em> for reading in the
 * window.
 *
 * Without a cache, this replaces the content of the tile buffer of
 * <em>map</em>, as reading single values does. In a map which is open for
 * writing, values which were not flushed are lost.
 *
 * The source code can be found in <em>getblock.c</em>.
 *
 *  \param map
 *  \param x0
 *  \param y0
 *  \param z0
 *  \param nx
 *  \param ny
 *  \param nz
 *  \param block
 *  \param type
 *  \return void
 */
void Rast3d_get_block(RASTER3D_Map *map, int x0, int y0, int z0, int nx, int ny,
                      int nz, void *block, int type)
{
    int x, y, z, xNext, yNext, zNext;
    size_t length = Rast3d_length(type);

    /* The part of the block which is inside of the region */
    int xBegin = RASTER3D_MAX(x0, 0);
    int yBegin = RASTER3D_MAX(y0, 0);
    int zBegin = RASTER3D_MAX(z0, 0);
    int xEnd = RASTER3D_MIN(x0 + nx, map->region.cols);
    int yEnd = RASTER3D_MIN(y0 + ny, map->region.rows);
    int zEnd = RASTER3D_MIN(z0 + nz, map->region.depths);

    if (xBegin > x0 || yBegin > y0 || zBegin > z0 || xEnd < x0 + nx ||
        yEnd < y0 + ny || zEnd < z0 + nz)
        for (z = 0; z < nz; z++)
            Rast3d_set_null_value(G_incr_void_ptr(block, length * nx * ny * z),
                                  nx * ny, type);

    /* Each step goes to the beginning of the next tile. */
    for (z = zBegin; z < zEnd; z = zNext) {
        zNext = RASTER3D_MIN(zEnd, (z / map->tileZ + 1) * map->tileZ);
        for (y = yBegin; y < yEnd; y = yNext) {
            yNext = RASTER3D_MIN(yEnd, (y / map->tileY + 1) * map->tileY);
            for (x = xBegin; x < xEnd; x = xNext) {
                int tileIndex, offset, row, depth;
                const void *tile;

                xNext = RASTER3D_MIN(xEnd, (x / map->tileX + 1) * map->tileX);
                Rast3d_coord2tile_index(map, x, y, z, &tileIndex, &offset);
                tile = Rast3d_get_tile_ptr(map, tileIndex);
                if (tile == NULL)
                    Rast3d_fatal_error(
                        "Rast3d_get_block: error in Rast3d_get_tile_ptr");

                for (depth = z; depth < zNext; depth++)
                    for (row = y; row < yNext; row++) {
                        size_t cell =
                            ((size_t)(depth - z0) * ny + (row - y0)) * nx +
                            (x - x0);

                        Rast3d_copy_values(
                            tile,
                            offset + (depth - z) * map->tileXY +
                                (row - y) * map->tileX,
                            map->typeIntern,
                            G_incr_void_ptr(block, cell * length), 0, type,
                            xNext - x);
                    }
            }
        }
    }
}

/*---------------------------------------------------------------------------*/

/* Get the region-coordinates of the first cell of a block in
 * window-coordinates. Return 1 if the other cells of the block follow in the
 * region without gaps and repetitions, and 0 otherwise.
 *
 * The conversion is the one in Rast3d_nearest_neighbor(). The axes are
 * independent, so step i converts cell i of each axis. */
static int get_region_block(RASTER3D_Map *map, int x0, int y0, int z0, int nx,
                            int ny, int nz, int *col0, int *row0, int *depth0)
{
    int i;
    int n = RASTER3D_MAX(nx, RASTER3D_MAX(ny, nz));

    for (i = 0; i < n; i++) {
        double north, east, top;
        int col, row, depth;

        Rast3d_coord2location(&map->window, x0 + i + 0.5, y0 + i + 0.5,
                              z0 + i + 0.5, &north, &east, &top);
        Rast3d_location2coord(&map->region, north, east, top, &col, &row,
                              &depth);
        if (i == 0) {
            *col0 = col;
            *row0 = row;
            *depth0 = depth;
        }
        else if ((i < nx && col != *col0 + i) || (i < ny && row != *row0 + i) ||
                 (i < nz && depth != *depth0 + i))
            return 0;
    }
    return n > 0;
}

/*!
 * \brief Read a block of cells in window coordinates
 *
 * Copies the cells contained in the block (cube) with vertices
 * <em>(x0, y0, z0)</em> and <em>(x0 + nx - 1, y0 + ny - 1, z0 + nz - 1)</em>
 * into <em>block</em>. The cell-values in <em>block</em> are of <em>type</em>.
 * They are ordered by depths, rows, and columns, with columns changing fastest.
 *
 * The coordinates are window-coordinates and the values are resampled to the
 * window of <em>map</em> as in <em>Rast3d_get_value()</em>. Cells outside of
 * the window are NULL-values, also when the map has values there.
 *
 * When the cells of the block are a block of cells of the map, e.g., because
 * the window and the map have the same resolution and are aligned, they are
 * read with <em>Rast3d_get_block()</em>, which is faster than reading each cell
 * with <em>Rast3d_get_value()</em>.
 *
 *  \param map
 *  \param x0
 *  \param y0
 *  \param z0
 *  \param nx
 *  \param ny
 *  \param nz
 *  \param block
 *  \param type
 *  \return void
 */
void Rast3d_get_block_window(RASTER3D_Map *map, int x0, int y0, int z0, int nx,
                             int ny, int nz, void *block, int type)
{
    int x, y, z, col, row, depth;
    size_t length = Rast3d_length(type);
    const RASTER3D_Region *window = &map->window;
    void (*resample)(RASTER3D_Map *, int, int, int, void *, int);

    Rast3d_get_resampling_fun(map, &resample);
    if (resample == Rast3d_nearest_neighbor && x0 >= 0 && y0 >= 0 && z0 >= 0 &&
        x0 + nx <= window->cols && y0 + ny <= window->rows &&
        z0 + nz <= window->depths &&
        get_region_block(map, x0, y0, z0, nx, ny, nz, &col, &row, &depth)) {
        Rast3d_get_block(map, col, row, depth, nx, ny, nz, block, type);
        return;
    }

    for (z = z0; z < z0 + nz; z++)
        for (y = y0; y < y0 + ny; y++)
            for (x = x0; x < x0 + nx; x++) {
                if (x < 0 || y < 0 || z < 0 || x >= window->cols ||
                    y >= window->rows || z >= window->depths)
                    Rast3d_set_null_value(block, 1, type);
                else
                    Rast3d_get_value(map, x, y, z, block, type);
                block = G_incr_void_ptr(block, length);
            }
}

/*---------------------------------------------------------------------------*/

/*!
 * \brief Read a block of cells in region coordinates
 *
 * \deprecated Use <em>Rast3d_get_block()</em>, which does the same and works
 * with and without a cache.
 *
 *  \param map
 *  \param x0
 *  \param y0
 *  \param z0
 *  \param nx
 *  \param ny
 *  \param nz
 *  \param block
 *  \param type
 *  \return void
 */
void Rast3d_get_block_nocache(RASTER3D_Map *map, int x0, int y0, int z0, int nx,
                              int ny, int nz, void *block, int type)
{
    Rast3d_get_block(map, x0, y0, z0, nx, ny, nz, block, type);
}
