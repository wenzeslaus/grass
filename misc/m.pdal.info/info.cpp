/****************************************************************************
 *
 * MODULE:       m.pdal.info
 * PURPOSE:      Reading of point cloud metadata using PDAL
 * AUTHOR(S):    Vaclav Petras
 *               CRS comparison and extent reprojection based on r.in.pdal
 *               by Markus Metz, Vaclav Petras, and Maris Nartiss
 * SPDX-FileCopyrightText: 2026 Vaclav Petras
 * SPDX-FileCopyrightText: GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 *****************************************************************************/

#include <algorithm>
#include <cmath>
#include <exception>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include <pdal/Options.hpp>
#include <pdal/PointLayout.hpp>
#include <pdal/PointTable.hpp>
#include <pdal/PointView.hpp>
#include <pdal/QuickInfo.hpp>
#include <pdal/SpatialReference.hpp>
#include <pdal/StageFactory.hpp>
#include <pdal/filters/ReprojectionFilter.hpp>
#include <pdal/filters/StreamCallbackFilter.hpp>
#include <pdal/io/BufferReader.hpp>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

extern "C" {
#include <grass/gis.h>
#include <grass/glocale.h>
#include <grass/gprojects.h>
#include <ogr_srs_api.h>
}

#include "info.h"

/* Number of points PDAL keeps in memory when streaming */
#define STREAM_CAPACITY  10000

/* Number of parts into which the sides of an extent are divided for
 * reprojection because straight lines may become curves */
#define EXTENT_DIVISIONS 20

/* PDAL represents an unset extent by minima larger than maxima. */
bool extent_is_known(const pdal::BOX3D &extent)
{
    return std::isfinite(extent.minx) && std::isfinite(extent.maxx) &&
           std::isfinite(extent.miny) && std::isfinite(extent.maxy) &&
           std::isfinite(extent.minz) && std::isfinite(extent.maxz) &&
           extent.minx <= extent.maxx && extent.miny <= extent.maxy &&
           extent.minz <= extent.maxz;
}

/* The stage is owned by the factory. */
static pdal::Stage *create_reader(pdal::StageFactory &factory,
                                  const FileInfo &info)
{
    pdal::Stage *reader = factory.createStage(info.reader);

    if (!reader)
        G_fatal_error(_("PDAL reader <%s> needed for file '%s' is not "
                        "available"),
                      info.reader.c_str(), info.path.c_str());
    pdal::Options options;
    options.add("filename", info.path);
    reader->setOptions(options);
    return reader;
}

/* Get number of points and extent from the file header if possible. */
static bool read_summary(pdal::StageFactory &factory, FileInfo &info)
{
    /* A text file has no header with these values, and what PDAL returns for
     * it here depends on the PDAL version. */
    if (info.reader == "readers.text")
        return false;

    pdal::QuickInfo summary = create_reader(factory, info)->preview();

    /* Some readers provide the number of points, but not the extent. */
    if (!summary.valid() || summary.m_pointCount == 0 ||
        !extent_is_known(summary.m_bounds))
        return false;
    info.points = summary.m_pointCount;
    info.extent = summary.m_bounds;
    return true;
}

/* Get number of points and extent by reading all the points. */
static void scan_points(pdal::StageFactory &factory, FileInfo &info)
{
    pdal::Stage *reader = create_reader(factory, info);

    info.scanned = true;
    G_verbose_message(_("Reading all points in file '%s'..."),
                      info.path.c_str());

    /* PDAL returns zeros for dimensions which are not in the file. */
    bool has_xy =
        std::count(info.dimensions.begin(), info.dimensions.end(), "X") > 0 &&
        std::count(info.dimensions.begin(), info.dimensions.end(), "Y") > 0;

    auto add_point = [&info, has_xy](pdal::PointRef &point) {
        info.points++;
        if (!has_xy)
            return true;
        info.extent.grow(point.getFieldAs<double>(pdal::Dimension::Id::X),
                         point.getFieldAs<double>(pdal::Dimension::Id::Y),
                         point.getFieldAs<double>(pdal::Dimension::Id::Z));
        return true;
    };

    if (reader->pipelineStreamable()) {
        pdal::StreamCallbackFilter callback;
        callback.setInput(*reader);
        callback.setCallback(add_point);
        pdal::FixedPointTable table(STREAM_CAPACITY);
        callback.prepare(table);
        callback.execute(table);
        return;
    }
    /* Readers without streaming support load all points to memory. */
    pdal::PointTable table;
    reader->prepare(table);
    for (const pdal::PointViewPtr &view : reader->execute(table)) {
        for (pdal::PointId i = 0; i < view->size(); i++) {
            pdal::PointRef point = view->point(i);
            add_point(point);
        }
    }
}

/* Get name of the CRS which is the first quoted string in WKT. */
static std::string crs_name_from_wkt(const std::string &wkt)
{
    size_t start = wkt.find('"');

    if (start == std::string::npos)
        return "";
    size_t end = wkt.find('"', start + 1);

    if (end == std::string::npos)
        return "";
    return wkt.substr(start + 1, end - start - 1);
}

/* Get authority and code of the horizontal part of the CRS as AUTHORITY:code.
 *
 * GDAL is used because PDAL returns only the code, and the authority is not
 * always EPSG. For a CRS without a code, GDAL can still identify the EPSG code
 * in some cases, such as UTM zones. Returns an empty string if there is no
 * code. */
static std::string identify_horizontal_code(const pdal::SpatialReference &crs)
{
    std::string result;
    OGRSpatialReferenceH srs =
        OSRNewSpatialReference(crs.getHorizontal().c_str());

    if (!srs)
        return result;
    /* Failure means only that nothing was added to the CRS. */
    OSRAutoIdentifyEPSG(srs);
    const char *authority = OSRGetAuthorityName(srs, nullptr);
    const char *code = OSRGetAuthorityCode(srs, nullptr);

    if (authority && code)
        result = std::string(authority) + ":" + code;
    OSRDestroySpatialReference(srs);
    return result;
}

/* Compare the CRS with the CRS of the current project in the same way as the
 * tools importing point clouds do. */
static bool crs_matches_project(const std::string &wkt)
{
    struct Key_Value *project_info = NULL, *project_units = NULL;
    struct Key_Value *file_info = NULL, *file_units = NULL;
    struct Cell_head cellhd = {};

    if (GPJ_wkt_to_grass(&cellhd, &file_info, &file_units, wkt.c_str(), 0) < 0)
        G_warning(_("Unable to convert CRS of the file to GRASS format for "
                    "comparison with CRS of the project"));
    if (G_projection() != PROJECTION_XY) {
        project_info = G_get_projinfo();
        project_units = G_get_projunits();
    }
    bool match = G_projection() == cellhd.proj &&
                 G_compare_projections(project_info, project_units, file_info,
                                       file_units) == TRUE;

    G_free_key_value(project_info);
    G_free_key_value(project_units);
    G_free_key_value(file_info);
    G_free_key_value(file_units);
    return match;
}

static std::string get_project_wkt()
{
    struct Key_Value *info = G_get_projinfo();
    struct Key_Value *units = G_get_projunits();
    char *project_wkt = GPJ_grass_to_wkt(info, units, FALSE, FALSE);
    std::string wkt = project_wkt ? project_wkt : "";

    G_free(project_wkt);
    G_free_key_value(info);
    G_free_key_value(units);
    return wkt;
}

/* Get extent of a box transformed to the CRS of the current project.
 *
 * Uses points on the sides of the box, not only its corners, because sides of
 * the box are generally not straight lines after the transformation. */
static pdal::BOX3D reproject_extent(const pdal::BOX3D &extent,
                                    const std::string &wkt)
{
    pdal::PointTable table;
    table.layout()->registerDim(pdal::Dimension::Id::X);
    table.layout()->registerDim(pdal::Dimension::Id::Y);
    table.layout()->registerDim(pdal::Dimension::Id::Z);
    pdal::PointViewPtr view(new pdal::PointView(table));

    auto add_point = [&view](double x, double y, double z) {
        pdal::PointId id = view->size();
        view->setField(pdal::Dimension::Id::X, id, x);
        view->setField(pdal::Dimension::Id::Y, id, y);
        view->setField(pdal::Dimension::Id::Z, id, z);
    };

    for (double z : {extent.minz, extent.maxz}) {
        for (int i = 0; i <= EXTENT_DIVISIONS; i++) {
            double t = i / (double)EXTENT_DIVISIONS;
            double x = extent.minx + t * (extent.maxx - extent.minx);
            double y = extent.miny + t * (extent.maxy - extent.miny);
            add_point(x, extent.miny, z);
            add_point(x, extent.maxy, z);
            add_point(extent.minx, y, z);
            add_point(extent.maxx, y, z);
        }
    }

    pdal::BufferReader reader;
    reader.addView(view);
    pdal::Options options;
    options.add("in_srs", wkt);
    options.add("out_srs", get_project_wkt());
    /* Without this, the points which cannot be transformed are left out and
     * the resulting extent would be too small. */
    options.add("error_on_failure", true);
    pdal::ReprojectionFilter filter;
    filter.setOptions(options);
    filter.setInput(reader);
    filter.prepare(table);

    pdal::BOX3D result;
    for (const pdal::PointViewPtr &output : filter.execute(table))
        output->calculateBounds(result);
    return result;
}

/* Fill in the extent in the CRS of the project.
 *
 * When a transformation is not possible because the CRS of the file or of the
 * project is not known, the coordinates are used as they are, which is also
 * how they can be imported. */
static void set_project_extent(FileInfo &info)
{
    if (!extent_is_known(info.extent))
        return;
    if (info.crs_match == CrsMatch::Yes) {
        info.project_extent = info.extent;
        return;
    }
    if (info.crs_match == CrsMatch::Unknown) {
        if (G_projection() != PROJECTION_XY)
            G_warning(_("CRS of file '%s' is not known, assuming that its "
                        "coordinates are in the CRS of the project"),
                      info.path.c_str());
        info.project_extent = info.extent;
        return;
    }
    if (G_projection() == PROJECTION_XY) {
        G_warning(_("The current project does not have a CRS, extent of file "
                    "'%s' is not reprojected"),
                  info.path.c_str());
        info.project_extent = info.extent;
        return;
    }
    try {
        info.project_extent = reproject_extent(info.extent, info.crs_wkt);
        info.reprojected = true;
    }
    catch (const std::exception &error) {
        G_warning(_("Unable to reproject extent of file '%s' to the CRS of "
                    "the project: %s"),
                  info.path.c_str(), error.what());
    }
}

/* Collect information about one file.
 *
 * Number of points and extent are from the file header unless a scan is
 * requested or the header does not provide them. Ends with a fatal error if
 * the file cannot be read. */
FileInfo get_file_info(const std::string &path, bool scan)
{
    FileInfo info;
    pdal::StageFactory factory;

    info.path = path;
    info.reader = factory.inferReaderDriver(path);
    if (info.reader.empty())
        G_fatal_error(_("Cannot determine format of file '%s'"), path.c_str());

    try {
        pdal::Stage *reader = create_reader(factory, info);
        pdal::PointTable table;
        reader->prepare(table);

        for (pdal::Dimension::Id id : table.layout()->dims())
            info.dimensions.push_back(table.layout()->dimName(id));
        info.metadata = reader->getMetadata();

        pdal::SpatialReference crs = reader->getSpatialReference();
        if (!crs.empty() && crs.valid()) {
            info.crs_wkt = crs.getWKT();
            info.crs_name = crs_name_from_wkt(info.crs_wkt);
            info.crs_horizontal_code = identify_horizontal_code(crs);
            info.crs_match = crs_matches_project(info.crs_wkt) ? CrsMatch::Yes
                                                               : CrsMatch::No;
        }

        if (scan || !read_summary(factory, info))
            scan_points(factory, info);
    }
    catch (const std::exception &error) {
        G_fatal_error(_("Unable to read file '%s': %s"), path.c_str(),
                      error.what());
    }
    set_project_extent(info);
    return info;
}

/* Get total number of points and extent covering all files.
 *
 * Files without points do not influence the extent. When the extent of a file
 * with points is not known, neither is the extent of all files. */
Summary summarize(const std::vector<FileInfo> &files)
{
    Summary summary;
    bool complete = true;

    for (const FileInfo &info : files) {
        summary.points += info.points;
        if (extent_is_known(info.project_extent))
            summary.project_extent.grow(info.project_extent);
        else if (info.points > 0)
            complete = false;
    }
    if (!complete)
        summary.project_extent.clear();
    return summary;
}
