/*!
   \file flowline.c

   \brief Generates flowlines as vector lines

   SPDX-FileCopyrightText: 2014 GRASS Development Team
   SPDX-License-Identifier: GPL-2.0-or-later

   \author Anna Petrasova
 */

#include <grass/raster3d.h>
#include <grass/vector.h>
#include <grass/glocale.h>
#include <grass/dbmi.h>

#include "r3flow_structs.h"
#include "integrate.h"
#include "flowline.h"
#include "voxel_traversal.h"

/* Flow lines are followed to the edge of the region with steps which get
   shorter until the longest step is this part of the voxel diagonal. The last
   step is straight. */
#define MAX_STRAIGHT_STEP 0.1

static void write_segment(struct Map_info *flowline_vec,
                          struct line_pnts *points, struct line_cats *cats,
                          const double *point, int *cat)
{
    Vect_append_point(points, point[0], point[1], point[2]);

    Vect_cat_set(cats, 1, *cat);
    (*cat)++;
    Vect_write_line(flowline_vec, GV_LINE, points, cats);
    Vect_reset_line(points);
    Vect_reset_cats(cats);
    Vect_append_point(points, point[0], point[1], point[2]);
}

static void write_segment_db(struct field_info *finfo, dbDriver *driver,
                             dbString *sql, const double velocity,
                             double scalar_value, double sampled_map_value,
                             int write_scalar, int use_sampled_map,
                             const int cat)
{
    char buf[200];

    snprintf(buf, sizeof(buf), "insert into %s values (%d, %e", finfo->table,
             cat, velocity);
    db_set_string(sql, buf);
    if (write_scalar) {
        snprintf(buf, sizeof(buf), ", %e", scalar_value);
        db_append_string(sql, buf);
    }
    if (use_sampled_map) {
        snprintf(buf, sizeof(buf), ", %e", sampled_map_value);
        db_append_string(sql, buf);
    }
    db_append_string(sql, ")");

    if (db_execute_immediate(driver, sql) != DB_OK) {
        G_fatal_error(_("Unable to insert new record: '%s'"),
                      db_get_string(sql));
    }
}

static double get_map_value(RASTER3D_Region *region, RASTER3D_Map *map,
                            double north, double east, double top)
{
    int col, row, depth;
    double val;

    Rast3d_location2coord(region, north, east, top, &col, &row, &depth);
    Rast3d_get_value(map, col, row, depth, &val, DCELL_TYPE);

    return val;
}

/*!
   \brief Computes flowline by integrating velocity field.

   \param region pointer to current 3D region
   \param seed starting seed (point)
   \param velocity_field pointer to array of 3 3D raster maps
   \param[in,out] voxels list of voxels crossed by the flow line, filled only
   for seeds used for flow accumulation
   \param integration pointer to integration struct
   \param flowline_vec pointer to Map_info struct of flowline vector
   \param cats pointer to line_cats struct of flowline vector
   \param points pointer to line_pnts struct of flowline vector
   \param[in,out] cat starting category of the newly created flow line
   \param if_table TRUE if attribute table should be created and filled
 */
void compute_flowline(RASTER3D_Region *region, const struct Seed *seed,
                      struct Gradient_info *gradient_info,
                      struct Voxel_list *voxels, RASTER3D_Map *sampled_map,
                      struct Integration *integration,
                      struct Map_info *flowline_vec, struct line_cats *cats,
                      struct line_pnts *points, int *cat, int if_table,
                      struct field_info *finfo, dbDriver *driver)
{
    int i, count;
    double delta_t;
    double velocity_norm;
    double point[3], new_point[3];
    double vel[3];
    double min_step, max_step;
    double shortening = 1; /* factor for steps close to the edge */
    const int sign = integration->actual_direction == FLOWDIR_UP ? 1 : -1;
    DCELL scalar_value;
    DCELL sampled_map_value;
    dbString sql;
    double velocity;

    point[0] = seed->x;
    point[1] = seed->y;
    point[2] = seed->z;

    if (seed->flowline) {
        /* append first point */
        Vect_append_point(points, seed->x, seed->y, seed->z);
        db_init_string(&sql);
    }
    count = 1;
    while (count <= integration->limit) {
        if (get_velocity(region, gradient_info, point[0], point[1], point[2],
                         &vel[0], &vel[1], &vel[2]) < 0)
            break; /* outside region */
        velocity_norm = norm(vel[0], vel[1], vel[2]);

        if (velocity_norm <= VELOCITY_EPSILON)
            break; /* zero velocity means end of propagation */

        /* convert to time */
        delta_t = get_time_step(integration->unit, integration->step,
                                velocity_norm, integration->cell_size);

        /* integrate */
        min_step = get_time_step("cell", integration->min_step, velocity_norm,
                                 integration->cell_size);
        max_step = get_time_step("cell", integration->max_step, velocity_norm,
                                 integration->cell_size);
        delta_t *= sign * shortening;
        min_step *= shortening;
        max_step *= shortening;
        if (rk45_integrate_next(region, gradient_info, point, new_point,
                                &delta_t, &velocity, min_step, max_step,
                                integration->max_error) < 0) {
            /* The step failed, so the edge of the region or a place without
               flow is near. */
            if (!seed->flowaccum)
                break;
            if (shortening * integration->max_step <= MAX_STRAIGHT_STEP) {
                /* The steps are short now, so finish with a straight step over
                   the edge. Twice the longest step is a margin. */
                for (i = 0; i < 3; i++)
                    new_point[i] = point[i] + sign * 2 * max_step * vel[i];
                /* Inside of the region, flow lines end in a place without flow
                   and do not cross it. */
                if (!Rast3d_is_valid_location(region, new_point[1],
                                              new_point[0], new_point[2]))
                    traverse(region, point, new_point, voxels);
                break;
            }
            shortening /= 2;
            continue;
        }

        /* Written lines end before the first step out of the region. */
        if (seed->flowline && shortening == 1) {
            if (if_table) {
                write_segment(flowline_vec, points, cats, new_point, cat);
                if (gradient_info->compute_gradient)
                    scalar_value =
                        get_map_value(region, gradient_info->scalar_map,
                                      point[1], point[0], point[2]);
                if (sampled_map)
                    sampled_map_value = get_map_value(
                        region, sampled_map, point[1], point[0], point[2]);
                write_segment_db(finfo, driver, &sql, velocity, scalar_value,
                                 sampled_map_value,
                                 gradient_info->compute_gradient,
                                 sampled_map ? 1 : 0, *cat - 1);
            }
            else
                Vect_append_point(points, new_point[0], new_point[1],
                                  new_point[2]);
        }
        if (seed->flowaccum)
            traverse(region, point, new_point, voxels);
        for (i = 0; i < 3; i++) {
            point[i] = new_point[i];
        }
        count++;
    }
    if (seed->flowline) {
        if (points->n_points > 1) {
            Vect_cat_set(cats, 1, *cat);
            (*cat)++;
            Vect_write_line(flowline_vec, GV_LINE, points, cats);
            G_debug(1, "Flowline ended after %d steps", count - 1);
        }
        Vect_reset_line(points);
        Vect_reset_cats(cats);
        db_free_string(&sql);
    }
}
