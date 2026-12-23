/****************************************************************************
 *
 * MODULE:    r3.in.pdal
 *
 * AUTHOR(S): Vaclav Petras
 *
 * PURPOSE:   Binning of points into 3D cells
 *
 * SPDX-FileCopyrightText: 2026 Vaclav Petras
 * SPDX-FileCopyrightText: GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 *****************************************************************************/

#ifndef POINT_BINNING3D_H
#define POINT_BINNING3D_H

#include <grass/raster3d.h>

/* Names of the output 3D raster maps, NULL for those not requested */
struct BinningOutputs {
    const char *n;
    const char *sum;
    const char *mean;
    const char *proportional_n;
    const char *proportional_sum;
};

/* Accumulated values in memory, arrays which are not needed are NULL */
struct PointBinning3D {
    RASTER3D_Region region;
    /* One item per 3D cell */
    unsigned int *n;
    double *sum;
    /* One item per vertical column of cells, which can have more points than
     * a 3D cell, so its count has a larger type */
    unsigned long long *column_n;
    double *column_sum;
    /* The memory block with all the arrays */
    void *memory;
};

void point_binning3d_allocate(struct PointBinning3D *binning,
                              const struct BinningOutputs *outputs);
int point_binning3d_uses_values(const struct PointBinning3D *binning);
int point_binning3d_add_point(struct PointBinning3D *binning, double x,
                              double y, double z, double value);
void point_binning3d_write(const struct PointBinning3D *binning,
                           const struct BinningOutputs *outputs,
                           const char *source);
void point_binning3d_free(struct PointBinning3D *binning);

#endif /* POINT_BINNING3D_H */
