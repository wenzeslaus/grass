/*
 * v.in.pdal vector mask
 *
 * SPDX-FileCopyrightText: 2015-2026 Vaclav Petras
 * SPDX-FileCopyrightText: GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 */

#include <grass/gis.h>
#include <grass/glocale.h>
#include <grass/vector.h>

#include "vector_mask.h"

/**
 * Open a vector map and collect its areas which form the mask
 *
 * An area is used when it has a centroid with a category in the given layer.
 * Layer -1 accepts any area with a centroid. An area without a centroid is
 * typically a hole in another area, so it is never part of the mask.
 *
 * Ends with a fatal error when there are no such areas.
 */
void vector_mask_init(struct VectorMask *vector_mask, const char *name,
                      const char *layer, int invert_mask)
{
    struct Map_info *map = &vector_mask->map_info;

    Vect_set_open_level(2);
    if (Vect_open_old2(map, name, "", layer) < 0)
        G_fatal_error(_("Unable to open vector map <%s>"), name);

    int field = Vect_get_field_number(map, layer);
    int n_areas = Vect_get_num_areas(map);
    int n_used = 0;
    int n_skipped = 0;

    vector_mask->inverted = invert_mask;
    vector_mask->candidates = Vect_new_boxlist(1);
    /* Area IDs start at 1. */
    vector_mask->used_areas = G_calloc(n_areas + 1, sizeof(char));

    for (int area = 1; area <= n_areas; area++) {
        if (!Vect_area_alive(map, area) ||
            Vect_get_area_centroid(map, area) < 1)
            continue;
        if (field != -1 && Vect_get_area_cat(map, area, field) < 0) {
            n_skipped++;
            continue;
        }
        vector_mask->used_areas[area] = 1;
        n_used++;
    }

    if (!n_used) {
        if (field == -1)
            G_fatal_error(_("Vector map <%s> has no areas with a centroid"),
                          name);
        G_fatal_error(_("Vector map <%s> has no areas with a category in layer"
                        " <%s>. Use mask_layer=-1 to use areas regardless of"
                        " their categories."),
                      name, layer);
    }
    if (n_skipped)
        G_verbose_message(n_("%d area of vector map <%s> is not used as a mask"
                             " because it has no category in layer <%s>",
                             "%d areas of vector map <%s> are not used as a"
                             " mask because they have no category in layer"
                             " <%s>",
                             n_skipped),
                          n_skipped, name, layer);
}

void vector_mask_destroy(struct VectorMask *vector_mask)
{
    G_free(vector_mask->used_areas);
    Vect_destroy_boxlist(vector_mask->candidates);
    Vect_close(&vector_mask->map_info);
}

/**
 * Test if a point should be filtered out by the mask
 *
 * A point on the outer boundary of an area is in the area. Vect_find_area()
 * is not used because it finds no area for a point on a boundary, so points
 * on a boundary between two areas of the mask would be lost.
 *
 * \return TRUE if the point is filtered out, FALSE otherwise
 */
int vector_mask_is_out(struct VectorMask *vector_mask, double x, double y)
{
    struct boxlist *candidates = vector_mask->candidates;
    struct bound_box box = {.N = y,
                            .S = y,
                            .E = x,
                            .W = x,
                            .T = PORT_DOUBLE_MAX,
                            .B = -PORT_DOUBLE_MAX};
    int in_mask = FALSE;

    Vect_select_areas_by_box(&vector_mask->map_info, &box, candidates);
    for (int i = 0; i < candidates->n_values && !in_mask; i++) {
        int area = candidates->id[i];

        if (vector_mask->used_areas[area] &&
            Vect_point_in_area(x, y, &vector_mask->map_info, area,
                               &candidates->box[i]))
            in_mask = TRUE;
    }
    return vector_mask->inverted ? in_mask : !in_mask;
}
