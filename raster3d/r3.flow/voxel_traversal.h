#ifndef VOXEL_TRAVERSAL_H
#define VOXEL_TRAVERSAL_H

#include <stddef.h>

#include <grass/raster3d.h>

struct Voxel_list {
    size_t *indices; /* ((depth * rows) + row) * cols + col */
    size_t count;
    size_t size; /* allocated size */
};

void traverse(const RASTER3D_Region *region, const double *start,
              const double *end, struct Voxel_list *voxels);
void accumulate_voxels(const RASTER3D_Region *region, struct Voxel_list *voxels,
                       RASTER3D_Map *flowacc);

#endif // VOXEL_TRAVERSAL_H
