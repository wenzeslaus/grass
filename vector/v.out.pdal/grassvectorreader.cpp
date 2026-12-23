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

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <stdexcept>

extern "C" {
#include <grass/glocale.h>
#include <grass/raster.h>
}

#include "grassvectorreader.h"

using pdal::Dimension::Id;

/* Categories which v.in.pdal and v.in.lidar use for return information */
enum ReturnCategory { RETURN_FIRST = 1, RETURN_MID = 2, RETURN_LAST = 3 };

[[noreturn]] static void fail(const char *format, ...)
    __attribute__((format(printf, 1, 2)));

/* Throw an exception with a formatted message
 *
 * Used instead of a fatal error, which would exit while PDAL has the output
 * file open.
 */
static void fail(const char *format, ...)
{
    char *buffer;
    va_list arguments;

    va_start(arguments, format);
    G_vasprintf(&buffer, format, arguments);
    va_end(arguments);

    std::string message(buffer);

    G_free(buffer);
    throw std::runtime_error(message);
}

/* Smallest value which is valid in LAS 1.4 for the given dimension */
static int min_value(Id dimension)
{
    return dimension == Id::ReturnNumber || dimension == Id::NumberOfReturns;
}

/* Largest value which LAS 1.4 can store in the given dimension */
static int max_value(Id dimension)
{
    switch (dimension) {
    case Id::ReturnNumber:
    case Id::NumberOfReturns:
        return 15;
    case Id::Classification:
        return 255;
    default:
        return 65535;
    }
}

/* Set a dimension from an attribute and fail for values which are not valid */
static void set_value(pdal::PointRef &point, Id dimension, double value,
                      int cat)
{
    /* The condition is negated to be true for NaN. */
    if (!(value >= min_value(dimension) && value <= max_value(dimension)))
        fail(_("Value %.10g (category %d) is out of range %d-%d for %s"), value,
             cat, min_value(dimension), max_value(dimension),
             pdal::Dimension::name(dimension).c_str());
    point.setField(dimension, static_cast<int>(value));
}

/* Get non-null attribute value of a category */
static dbCatVal *get_column_value(dbCatValArray *values, int cat)
{
    dbCatVal *value;

    if (db_CatValArray_get_value(values, cat, &value) != DB_OK)
        fail(_("No record for category %d in the attribute table"), cat);
    if (value->isNull)
        fail(_("NULL value for category %d"), cat);
    return value;
}

GrassVectorReader::GrassVectorReader(struct Map_info *map,
                                     const ExportSettings &settings)
    : map_(map), settings_(settings), line_(Vect_new_line_struct()),
      cats_(Vect_new_cats_struct()), has_point_(false), x_(0), y_(0), z_(0),
      offset_x_(0), offset_y_(0), offset_z_(0), cat_(-1), n_exported_(0)
{
    Vect_set_constraint_type(map_, GV_POINT);
    /* Skips points without a category in the layer; no effect for -1. */
    Vect_set_constraint_field(map_, settings_.layer);
    try {
        read_next_point();
    }
    catch (const std::exception &err) {
        set_error(err.what());
    }
    /* Coordinates are stored as 32-bit integers, so without an offset,
     * common projected coordinates do not fit with, e.g., millimeter scale.
     * Whole numbers keep the stored coordinates aligned with the scale. */
    if (has_point_) {
        offset_x_ = std::floor(x_);
        offset_y_ = std::floor(y_);
        offset_z_ = std::floor(z_);
    }
}

GrassVectorReader::~GrassVectorReader()
{
    Vect_destroy_line_struct(line_);
    Vect_destroy_cats_struct(cats_);
}

bool GrassVectorReader::has_color() const
{
    if (settings_.rgb_layer || settings_.rgb_column_values ||
        settings_.color_table)
        return true;
    for (const ColumnDimension &column : settings_.columns) {
        if (column.dimension == Id::Red)
            return true;
    }
    return false;
}

void GrassVectorReader::addDimensions(pdal::PointLayoutPtr layout)
{
    layout->registerDims({Id::X, Id::Y, Id::Z, Id::ReturnNumber,
                          Id::NumberOfReturns, Id::Classification});
    if (has_color())
        layout->registerDims({Id::Red, Id::Green, Id::Blue});
}

/* Used by PDAL when the writer needs all points at once */
pdal::point_count_t GrassVectorReader::read(pdal::PointViewPtr view,
                                            pdal::point_count_t count)
{
    pdal::point_count_t n_read = 0;

    while (n_read < count && has_point_) {
        pdal::PointRef point = view->point(view->size());
        if (processOne(point))
            n_read++;
    }
    /* The writer did not start yet, so there is no file for it to finish. */
    if (!error_.empty())
        throw pdal::pdal_error(error_);
    return n_read;
}

/* Used by PDAL in the streaming mode
 *
 * An error ends the points instead of leaving the function as an exception,
 * because the LAS writer closes its file only when it finishes, not when it is
 * destroyed. The caller needs to check for the error after the execution.
 */
bool GrassVectorReader::processOne(pdal::PointRef &point)
{
    if (!has_point_)
        return false;
    try {
        check_coordinates();
        point.setField(Id::X, x_);
        point.setField(Id::Y, y_);
        point.setField(Id::Z, z_);
        set_attributes(point);
        n_exported_++;
        read_next_point();
    }
    catch (const std::exception &err) {
        set_error(err.what());
        return false;
    }
    return true;
}

/* Store the error message and stop providing points */
void GrassVectorReader::set_error(const std::string &message)
{
    error_ = message;
    has_point_ = false;
}

/* Fail when the current point cannot be stored with the scale and offset
 *
 * The COPC writer in PDAL does its own check in a thread, so its failure would
 * terminate the process.
 */
void GrassVectorReader::check_coordinates() const
{
    if (std::fabs(x_ - offset_x_) / settings_.xy_scale > INT32_MAX ||
        std::fabs(y_ - offset_y_) / settings_.xy_scale > INT32_MAX ||
        std::fabs(z_ - offset_z_) / settings_.z_scale > INT32_MAX)
        fail(_("Point at %f,%f,%f is too far from the first exported "
               "point at %.0f,%.0f,%.0f to be stored with the given "
               "scale. Use a larger value for the scale."),
             x_, y_, z_, offset_x_, offset_y_, offset_z_);
}

/* Advance to the next point which fulfills the selection */
void GrassVectorReader::read_next_point()
{
    has_point_ = false;
    while (true) {
        int type = Vect_read_next_line(map_, line_, cats_);

        if (type == -1)
            fail(_("Unable to read vector map"));
        if (type == -2)
            return;

        Vect_line_get_point(line_, 0, &x_, &y_, &z_);
        if (settings_.box && !Vect_point_in_box_2d(x_, y_, settings_.box))
            continue;

        if (!settings_.allowed_cats) {
            Vect_cat_get(cats_, settings_.layer, &cat_);
            has_point_ = true;
            return;
        }
        /* The first category in the selection provides the attributes. */
        for (int i = 0; i < cats_->n_cats; i++) {
            if (cats_->field[i] == settings_.layer &&
                Vect_cat_in_cat_list(cats_->cat[i], settings_.allowed_cats)) {
                cat_ = cats_->cat[i];
                has_point_ = true;
                return;
            }
        }
    }
}

/* Get category which stores a value of the current point */
int GrassVectorReader::get_layer_category(int layer) const
{
    int cat;

    if (!Vect_cat_get(cats_, layer, &cat))
        fail(_("Point at %f,%f has no category in layer %d"), x_, y_, layer);
    return cat;
}

void GrassVectorReader::set_color(pdal::PointRef &point, int red, int green,
                                  int blue) const
{
    point.setField(Id::Red, red);
    point.setField(Id::Green, green);
    point.setField(Id::Blue, blue);
}

void GrassVectorReader::set_attributes(pdal::PointRef &point)
{
    int red, green, blue;

    /* Without return information, each point is the only return of a pulse.
     * The COPC writer would otherwise write zeros, which are not valid. */
    point.setField(Id::ReturnNumber, 1);
    point.setField(Id::NumberOfReturns, 1);

    for (ColumnDimension &column : settings_.columns) {
        dbCatVal *value = get_column_value(&column.values, cat_);

        set_value(point, column.dimension,
                  column.values.ctype == DB_C_TYPE_INT ? value->val.i
                                                       : value->val.d,
                  cat_);
    }

    int return_number = point.getFieldAs<int>(Id::ReturnNumber);
    int n_returns = point.getFieldAs<int>(Id::NumberOfReturns);

    if (return_number > n_returns)
        fail(_("Return number %d is greater than number of returns %d "
               "(category %d)"),
             return_number, n_returns, cat_);

    if (settings_.rgb_column_values) {
        const char *color = db_get_string(
            get_column_value(settings_.rgb_column_values, cat_)->val.s);

        if (G_str_to_color(color, &red, &green, &blue) != 1)
            fail(_("Invalid color definition '%s' for category %d"), color,
                 cat_);
        set_color(point, red, green, blue);
    }
    if (settings_.color_table) {
        /* Categories without a color are exported as black. */
        if (Rast_get_c_color(&cat_, &red, &green, &blue,
                             settings_.color_table) != 1)
            red = green = blue = 0;
        set_color(point, red, green, blue);
    }
    if (settings_.return_layer) {
        int cat = get_layer_category(settings_.return_layer);

        /* Only first, mid, and last are known, not the actual numbers. */
        switch (cat) {
        case RETURN_FIRST:
            point.setField(Id::ReturnNumber, 1);
            point.setField(Id::NumberOfReturns, 1);
            break;
        case RETURN_MID:
            point.setField(Id::ReturnNumber, 2);
            point.setField(Id::NumberOfReturns, 3);
            break;
        case RETURN_LAST:
            point.setField(Id::ReturnNumber, 3);
            point.setField(Id::NumberOfReturns, 3);
            break;
        default:
            fail(_("Category %d in layer %d is not a return category "
                   "(1 is first, 2 is mid, 3 is last)"),
                 cat, settings_.return_layer);
        }
    }
    if (settings_.class_layer) {
        int cat = get_layer_category(settings_.class_layer);

        if (cat < 0 || cat > max_value(Id::Classification))
            fail(_("Category %d in layer %d is out of range 0-%d for "
                   "a class"),
                 cat, settings_.class_layer, max_value(Id::Classification));
        point.setField(Id::Classification, cat);
    }
    if (settings_.rgb_layer) {
        /* The import tools add one because category zero is not valid. */
        int rgb = get_layer_category(settings_.rgb_layer) - 1;

        set_color(point, (rgb >> 16) & 0xFF, (rgb >> 8) & 0xFF, rgb & 0xFF);
    }
}
