#include <grass/raster.h>
#include "raster3d_intern.h"

/*!
 * \brief
 *
 *  Is equivalent to Rast3d_put_value (map, x, y, z, &value, FCELL_TYPE).
 *
 *  \param map
 *  \param x
 *  \param y
 *  \param z
 *  \param value
 *  \return 1 ... if successful,
 *          0 ... otherwise.
 */
int Rast3d_put_float(RASTER3D_Map *map, int x, int y, int z, float value)
{
    int tileIndex, offs;
    float *tile;

    if (map->typeIntern == DCELL_TYPE)
        return (Rast3d_put_double(map, x, y, z, (double)value));

    Rast3d_coord2tile_index(map, x, y, z, &tileIndex, &offs);
    tile = (float *)Rast3d_get_tile_ptr(map, tileIndex);
    if (tile == NULL) {
        Rast3d_error("Rast3d_put_float: error in Rast3d_get_tile_ptr");
        return 0;
    }

    tile[offs] = value;
    return 1;
}

/*---------------------------------------------------------------------------*/

/*!
 * \brief
 *
 *  Is equivalent to Rast3d_put_value (map, x, y, z, &value, DCELL_TYPE).
 *
 *  \param map
 *  \param x
 *  \param y
 *  \param z
 *  \param value
 *  \return 1 ... if successful,
 *          0 ... otherwise.
 */
int Rast3d_put_double(RASTER3D_Map *map, int x, int y, int z, double value)
{
    int tileIndex, offs;
    double *tile;

    if (map->typeIntern == FCELL_TYPE)
        return (Rast3d_put_float(map, x, y, z, (float)value));

    Rast3d_coord2tile_index(map, x, y, z, &tileIndex, &offs);
    tile = (double *)Rast3d_get_tile_ptr(map, tileIndex);
    if (tile == NULL) {
        Rast3d_error("Rast3d_put_double: error in Rast3d_get_tile_ptr");
        return 0;
    }

    tile[offs] = value;
    return 1;
}

/*---------------------------------------------------------------------------*/

/*!
 * \brief
 *
 * After converting <em>*value</em> of <em>type</em> into the type specified
 * at the initialization time (i.e. <em>typeIntern</em>) this function writes
 * the value into the tile buffer corresponding to cell-coordinate <em>(x, y,
 * z)</em>.
 *
 *  \param map
 *  \param x
 *  \param y
 *  \param z
 *  \param value
 *  \param type
 *  \return 1 ... if successful,
 *          0 ... otherwise.
 */
int Rast3d_put_value(RASTER3D_Map *map, int x, int y, int z, const void *value,
                     int type)
{
    if (type == FCELL_TYPE)
        return (Rast3d_put_float(map, x, y, z, *((float *)value)));

    return (Rast3d_put_double(map, x, y, z, *((double *)value)));
}

/*---------------------------------------------------------------------------*/

/*!
 * \brief Write a row of cells
 *
 * Writes the values of the cells with cell-coordinates <em>(0, y, z)</em> to
 * <em>(cols - 1, y, z)</em>, where <em>cols</em> is the number of columns of
 * <em>map</em>, into the tile buffers. The result is the same as with
 * <em>Rast3d_put_value()</em> for each cell of the row, but each tile is
 * looked up only once.
 *
 * As in <em>Rast3d_put_value()</em>, <em>y</em> and <em>z</em> need to be in
 * the map. This is not checked.
 *
 * Without a cache, there is only one tile buffer, so the row needs to be in one
 * tile. Otherwise, nothing is written and the function returns 0. Write the
 * tile with <em>Rast3d_flush_tile()</em> before using another one.
 *
 *  \param map
 *  \param y
 *  \param z
 *  \param row values of the cells
 *  \param type type of the values in <em>row</em> (FCELL_TYPE or DCELL_TYPE)
 *  \return 1 ... if successful,
 *          0 ... otherwise, a part of the row may be written.
 */
int Rast3d_put_row(RASTER3D_Map *map, int y, int z, const void *row, int type)
{
    int x;
    int cols = map->region.cols;

    if (!map->useCache && cols > map->tileX) {
        Rast3d_error("Rast3d_put_row: a row in several tiles needs a cache");
        return 0;
    }

    for (x = 0; x < cols; x += map->tileX) {
        int tileIndex, offs;
        void *tile;

        Rast3d_coord2tile_index(map, x, y, z, &tileIndex, &offs);
        tile = Rast3d_get_tile_ptr(map, tileIndex);
        if (tile == NULL) {
            Rast3d_error("Rast3d_put_row: error in Rast3d_get_tile_ptr");
            return 0;
        }

        Rast3d_copy_values(row, x, type, tile, offs, map->typeIntern,
                           RASTER3D_MIN(map->tileX, cols - x));
    }
    return 1;
}
