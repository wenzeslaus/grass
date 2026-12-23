/*
 * v.in.pdal vector mask
 *
 * SPDX-FileCopyrightText: 2015-2026 Vaclav Petras
 * SPDX-FileCopyrightText: GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 */

#ifndef VECTOR_MASK_H
#define VECTOR_MASK_H

#include <grass/vector.h>

struct VectorMask {
    struct Map_info map_info;
    /** Flags for area IDs, nonzero for areas which form the mask */
    char *used_areas;
    /** Buffer for results of spatial index queries */
    struct boxlist *candidates;
    int inverted;
};

void vector_mask_init(struct VectorMask *vector_mask, const char *name,
                      const char *layer, int invert_mask);
void vector_mask_destroy(struct VectorMask *vector_mask);
int vector_mask_is_out(struct VectorMask *vector_mask, double x, double y);

#endif /* VECTOR_MASK_H */
