/***************************************************************************
 *
 * MODULE:       v.out.pdal
 *
 * AUTHOR(S):    Vaclav Petras
 *
 * PURPOSE:      Export vector points to a point cloud file using PDAL
 *
 * SPDX-FileCopyrightText: 2026 Vaclav Petras
 * SPDX-FileCopyrightText: 2026 GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 *****************************************************************************/

#ifndef GRASSVECTORREADER_H
#define GRASSVECTORREADER_H

#include <string>
#include <vector>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include <pdal/PointLayout.hpp>
#include <pdal/PointRef.hpp>
#include <pdal/PointView.hpp>
#include <pdal/Reader.hpp>
#include <pdal/Streamable.hpp>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

extern "C" {
#include <grass/colors.h>
#include <grass/dbmi.h>
#include <grass/gis.h>
#include <grass/vector.h>
}

/* Integer attribute column exported as a point cloud dimension */
struct ColumnDimension {
    pdal::Dimension::Id dimension;
    dbCatValArray values;
};

/* Selection of points and sources of their attributes
 *
 * Layers which are zero, and pointers which are null, are not used.
 */
struct ExportSettings {
    double xy_scale = 0.01;
    double z_scale = 0.01;
    int layer = -1;
    struct cat_list *allowed_cats = nullptr;
    const struct bound_box *box = nullptr;
    int return_layer = 0;
    int class_layer = 0;
    int rgb_layer = 0;
    std::vector<ColumnDimension> columns;
    dbCatValArray *rgb_column_values = nullptr;
    struct Colors *color_table = nullptr;
};

/* Points of a vector map wrapped as a PDAL Reader class
 *
 * The map is read sequentially, one point ahead of PDAL, so that the first
 * point is known before the PDAL pipeline is prepared.
 */
class GrassVectorReader : public pdal::Reader, public pdal::Streamable {
public:
    GrassVectorReader(struct Map_info *map, const ExportSettings &settings);
    ~GrassVectorReader();

    std::string getName() const override { return "readers.grassvector"; }

    /* Message of an error which ended the reading, empty without an error */
    const std::string &error() const { return error_; }
    bool has_point() const { return has_point_; }
    double offset_x() const { return offset_x_; }
    double offset_y() const { return offset_y_; }
    double offset_z() const { return offset_z_; }
    bool has_color() const;
    pdal::point_count_t n_exported() const { return n_exported_; }

private:
    void addDimensions(pdal::PointLayoutPtr layout) override;
    pdal::point_count_t read(pdal::PointViewPtr view,
                             pdal::point_count_t count) override;
    bool processOne(pdal::PointRef &point) override;

    void set_error(const std::string &message);
    void read_next_point();
    void check_coordinates() const;
    int get_layer_category(int layer) const;
    void set_color(pdal::PointRef &point, int red, int green, int blue) const;
    void set_attributes(pdal::PointRef &point);

    struct Map_info *map_;
    ExportSettings settings_;
    struct line_pnts *line_;
    struct line_cats *cats_;
    std::string error_;
    bool has_point_;
    double x_, y_, z_;
    double offset_x_, offset_y_, offset_z_;
    int cat_;
    pdal::point_count_t n_exported_;
};

#endif /* GRASSVECTORREADER_H */
