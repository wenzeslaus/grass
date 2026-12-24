/****************************************************************************
 *
 * MODULE:    r3.in.pdal
 *
 * AUTHOR(S): Vaclav Petras
 *
 * PURPOSE:   Binning of points into 3D cells as a PDAL stage
 *
 * SPDX-FileCopyrightText: 2026 Vaclav Petras
 * SPDX-FileCopyrightText: GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 *****************************************************************************/

#ifndef GRASSRASTER3DWRITER_H
#define GRASSRASTER3DWRITER_H

extern "C" {
#include <grass/gis.h>
#include <grass/raster.h>

#include "lidar.h"
#include "point_binning3d.h"
#include "rast_segment.h"
}

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include <pdal/Dimension.hpp>
#include <pdal/Streamable.hpp>
#include <pdal/Writer.hpp>
#include <pdal/pdal_features.hpp>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

// Since PDAL 2.7, writers without a file name have their own base class.
#if PDAL_VERSION_MAJOR > 2 || \
    (PDAL_VERSION_MAJOR == 2 && PDAL_VERSION_MINOR >= 7)
typedef pdal::NoFilenameWriter GrassWriterBase;
#else
typedef pdal::Writer GrassWriterBase;
#endif

// 3D binning code wrapped as a PDAL Writer class.
//
// Implements only the streaming mode.
class GrassRaster3dWriter : public GrassWriterBase, public pdal::Streamable {
public:
    GrassRaster3dWriter()
        : n_inside_(0), n_outside_(0), binning_(nullptr),
          dim_to_import_(pdal::Dimension::Id::Unknown), z_scale_(1),
          value_scale_(1), base_segment_(nullptr), input_region_(nullptr),
          base_raster_data_type_(FCELL_TYPE)
    {
    }

    std::string getName() const { return "writers.grassbinning3d"; }

    void set_binning(struct PointBinning3D *binning) { binning_ = binning; }

    // Set dimension to aggregate.
    //
    // The scale applies to all dimensions except Z which is transformed the
    // same way as the Z coordinate used to find the cell. When the dimension
    // is not set, only positions of points are used.
    void dim_to_import(pdal::Dimension::Id dim_to_import, double scale)
    {
        dim_to_import_ = dim_to_import;
        value_scale_ = scale;
    }

    void set_z_scale(double scale) { z_scale_ = scale; }

    void set_base_raster(SEGMENT *base_segment, struct Cell_head *region,
                         RASTER_MAP_TYPE rtype)
    {
        base_segment_ = base_segment;
        input_region_ = region;
        base_raster_data_type_ = rtype;
    }

    gpoint_count num_inside() const { return n_inside_; }
    gpoint_count num_outside() const { return n_outside_; }

private:
    virtual bool processOne(pdal::PointRef &point)
    {
        using pdal::Dimension::Id;

        double x = point.getFieldAs<double>(Id::X);
        double y = point.getFieldAs<double>(Id::Y);
        double z = point.getFieldAs<double>(Id::Z) * z_scale_;

        if (base_segment_) {
            double base_z = 0;

            // Points without a base raster value were removed by the filter.
            rast_segment_get_value_xy(base_segment_, input_region_,
                                      base_raster_data_type_, x, y, &base_z);
            z -= base_z;
        }

        double value = 0;

        if (dim_to_import_ == Id::Z)
            value = z;
        else if (dim_to_import_ != Id::Unknown)
            value = point.getFieldAs<double>(dim_to_import_) * value_scale_;

        if (!point_binning3d_add_point(binning_, x, y, z, value)) {
            n_outside_++;
            return false;
        }
        n_inside_++;
        return true;
    }

    gpoint_count n_inside_;
    gpoint_count n_outside_;

    struct PointBinning3D *binning_;
    pdal::Dimension::Id dim_to_import_;
    double z_scale_;
    double value_scale_;

    SEGMENT *base_segment_;
    struct Cell_head *input_region_;
    RASTER_MAP_TYPE base_raster_data_type_;
};

#endif // GRASSRASTER3DWRITER_H
