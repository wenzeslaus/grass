#include <math.h>
#include <stdlib.h>

#include <grass/raster3d.h>

#include "voxel_traversal.h"

/* Part of a segment which needs to be in a voxel to count the voxel as crossed.
   A segment through an edge or a corner only touches the other voxels there,
   but with rounding errors, it can cross them in a very short part. */
#define MIN_CROSSED_PART 1e-6

static void add_voxel(const RASTER3D_Region *region, int x, int y, int z,
                      struct Voxel_list *voxels)
{
    /* Voxels outside of the region are skipped. */
    if (x < 0 || x >= region->cols || y < 0 || y >= region->rows || z < 0 ||
        z >= region->depths)
        return;
    if (voxels->count == voxels->size) {
        voxels->size = voxels->size ? 2 * voxels->size : 64;
        voxels->indices =
            G_realloc(voxels->indices, voxels->size * sizeof(size_t));
    }
    voxels->indices[voxels->count++] =
        ((size_t)z * region->rows + y) * region->cols + x;
}

/*!
   \brief Finds voxels crossed by a straight segment.

   Voxels which are only touched in a corner or an edge and voxels outside of
   the region are not included.

   \param region pointer to current 3D region
   \param start,end geographic coordinates (x, y, z) of the segment
   \param[in,out] voxels list to which the voxels are added
 */
void traverse(const RASTER3D_Region *region, const double *start,
              const double *end, struct Voxel_list *voxels)
{
    const double origin[3] = {region->west, region->south, region->bottom};
    const double size[3] = {region->ew_res, region->ns_res, region->tb_res};
    int voxel[3], step[3];
    /* Positions on the segment are from 0 (start) to 1 (end). */
    double next_boundary[3]; /* position of the next boundary in each axis */
    double between[3];       /* distance of two boundaries in each axis */
    double enter, leave;
    int i;

    for (i = 0; i < 3; i++) {
        double coordinate = (start[i] - origin[i]) / size[i];
        double length = (end[i] - start[i]) / size[i];

        voxel[i] = (int)floor(coordinate);
        step[i] = length > 0 ? 1 : -1;
        if (length == 0) {
            /* No boundary is crossed in this axis. */
            next_boundary[i] = between[i] = HUGE_VAL;
            continue;
        }
        between[i] = 1 / fabs(length);
        next_boundary[i] =
            (length > 0 ? voxel[i] + 1 - coordinate : coordinate - voxel[i]) *
            between[i];
    }

    for (enter = 0; enter < 1; enter = leave) {
        leave = fmin(fmin(next_boundary[0], next_boundary[1]),
                     fmin(next_boundary[2], 1));
        if (leave - enter > MIN_CROSSED_PART)
            /* Rows are numbered from the north. */
            add_voxel(region, voxel[0], region->rows - 1 - voxel[1], voxel[2],
                      voxels);
        for (i = 0; i < 3; i++) {
            if (next_boundary[i] <= leave) {
                voxel[i] += step[i];
                next_boundary[i] += between[i];
            }
        }
    }
}

static int compare_indices(const void *a, const void *b)
{
    size_t first = *(const size_t *)a, second = *(const size_t *)b;

    return (first > second) - (first < second);
}

/*!
   \brief Adds one flow line to the flow accumulation.

   Each voxel is counted once even when the flow line returns to it. The list is
   empty afterwards.

   \param region pointer to current 3D region
   \param[in,out] voxels voxels crossed by the flow line in any order
   \param flowacc 3D raster map with flow accumulation
 */
void accumulate_voxels(const RASTER3D_Region *region, struct Voxel_list *voxels,
                       RASTER3D_Map *flowacc)
{
    size_t i;

    qsort(voxels->indices, voxels->count, sizeof(size_t), compare_indices);
    for (i = 0; i < voxels->count; i++) {
        size_t index = voxels->indices[i];
        int x, y, z;

        if (i > 0 && index == voxels->indices[i - 1])
            continue;
        x = index % region->cols;
        y = index / region->cols % region->rows;
        z = index / region->cols / region->rows;
        Rast3d_put_float(flowacc, x, y, z,
                         Rast3d_get_float(flowacc, x, y, z) + 1);
    }
    voxels->count = 0;
}
