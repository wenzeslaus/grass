#include <stdio.h>
#include <grass/gis.h>
#include "raster3d_intern.h"

/*--------------------------------------------------------------------------*/

/*!
 * \brief
 *
 * The default resampling function which uses nearest
 * neighbor resampling. This method converts the window coordinates
 * x, y, and z into region coordinates and returned the nearest neighbor.
 *
 *  \param map
 *  \param x
 *  \param y
 *  \param z
 *  \param value
 *  \param type
 *  \return void
 */
void Rast3d_nearest_neighbor(RASTER3D_Map *map, int x, int y, int z,
                             void *value, int type)
{
    double north, east, top;
    int row, col, depth;

    /* convert (x, y, z) window coordinates into (north, east, top) */
    Rast3d_coord2location(&(map->window), (double)x + 0.5, (double)y + 0.5,
                          (double)z + 0.5, &north, &east, &top);

    /* convert (north, east, top) into map region coordinates (row, col, depth)
     */
    Rast3d_location2coord(&(map->region), north, east, top, &col, &row, &depth);

    /* Get the value from the map in map-region resolution */
    Rast3d_get_value_region(map, col, row, depth, value, type);
}

/*--------------------------------------------------------------------------*/

/* Nearest neighbor resampling for a window which is the same grid as the
 * region of the map, so window coordinates are region coordinates.
 * Rast3d_get_value_region() is not used directly, because a caller can set it
 * as a resampling function, and it then has to stay when the window changes. */
static void nearest_neighbor_same_grid(RASTER3D_Map *map, int x, int y, int z,
                                       void *value, int type)
{
    Rast3d_get_value_region(map, x, y, z, value, type);
}

/* The resolutions are not compared, because Rast3d_adjust_region() computes
 * them from the edges and the numbers of cells for both regions. */
static int is_same_grid(const RASTER3D_Region *a, const RASTER3D_Region *b)
{
    return a->north == b->north && a->south == b->south && a->east == b->east &&
           a->west == b->west && a->top == b->top && a->bottom == b->bottom &&
           a->rows == b->rows && a->cols == b->cols && a->depths == b->depths;
}

/* Select the variant of the nearest neighbor resampling for the current window
 * of the map. A function set by a caller is kept. This needs to be called
 * after each change of the window or of the resampling function. */
void Rast3d__update_resampling_fun(RASTER3D_Map *map)
{
    if (map->resampleFun != Rast3d_nearest_neighbor &&
        map->resampleFun != nearest_neighbor_same_grid)
        return;
    map->resampleFun = is_same_grid(&(map->window), &(map->region))
                           ? nearest_neighbor_same_grid
                           : Rast3d_nearest_neighbor;
}

/*--------------------------------------------------------------------------*/

/*!
 * \brief
 *
 * Sets the resampling function to be used by
 * Rast3d_get_value () (cf.{g3d:G3d.getValue}). This function is defined
 * as follows:
 * \param map
 * \param resampleFun
 * \return void
 */
void Rast3d_set_resampling_fun(RASTER3D_Map *map,
                               void (*resampleFun)(RASTER3D_Map *, int, int,
                                                   int, void *, int))
{
    map->resampleFun = resampleFun;
    Rast3d__update_resampling_fun(map);
}

/*--------------------------------------------------------------------------*/

/*!
 * \brief
 *
 *
 * Returns in <em>resampleFun</em> a pointer to the resampling function used by
 * <em>map</em>. For the default resampling, this is Rast3d_nearest_neighbor()
 * for any window.
 *
 *  \return void
 */
void Rast3d_get_resampling_fun(RASTER3D_Map *map,
                               void (**resampleFun)(RASTER3D_Map *, int, int,
                                                    int, void *, int))
{
    *resampleFun = map->resampleFun == nearest_neighbor_same_grid
                       ? Rast3d_nearest_neighbor
                       : map->resampleFun;
}

/*--------------------------------------------------------------------------*/

/*!
 * \brief
 *
 *  Returns
 * in <em>nnFunPtr</em> a pointer to Rast3d_nearest_neighbor ()
 * (cf.{g3d:G3d.nearestNeighbor}).
 *
 *  \return void
 */
void Rast3d_get_nearest_neighbor_fun_ptr(void (**nnFunPtr)(RASTER3D_Map *, int,
                                                           int, int, void *,
                                                           int))
{
    *nnFunPtr = Rast3d_nearest_neighbor;
}
