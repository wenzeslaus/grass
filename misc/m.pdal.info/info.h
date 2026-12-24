/****************************************************************************
 *
 * MODULE:       m.pdal.info
 * PURPOSE:      Reading of point cloud metadata using PDAL
 * AUTHOR(S):    Vaclav Petras
 * SPDX-FileCopyrightText: 2026 Vaclav Petras
 * SPDX-FileCopyrightText: GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 *****************************************************************************/

#ifndef M_PDAL_INFO_INFO_H
#define M_PDAL_INFO_INFO_H

#include <string>
#include <vector>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include <pdal/Metadata.hpp>
#include <pdal/pdal_types.hpp>
#include <pdal/util/Bounds.hpp>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

enum class CrsMatch { Unknown, No, Yes };

struct FileInfo {
    std::string path;
    std::string reader;
    pdal::point_count_t points = 0;
    /* True if the points were read to get their number and the extent. */
    bool scanned = false;
    /* Extent in the CRS of the file */
    pdal::BOX3D extent;
    /* Extent in the CRS of the project */
    pdal::BOX3D project_extent;
    /* True if project_extent is a result of a coordinate transformation. */
    bool reprojected = false;
    /* CRS strings are empty when not available. */
    std::string crs_name;
    /* Authority and code (AUTHORITY:code) of the horizontal part of the CRS */
    std::string crs_horizontal_code;
    std::string crs_wkt;
    CrsMatch crs_match = CrsMatch::Unknown;
    std::vector<std::string> dimensions;
    /* Metadata as provided by the PDAL reader */
    pdal::MetadataNode metadata;
};

/* Summary of all files together */
struct Summary {
    pdal::point_count_t points = 0;
    /* Extent in the CRS of the project */
    pdal::BOX3D project_extent;
};

bool extent_is_known(const pdal::BOX3D &extent);
FileInfo get_file_info(const std::string &path, bool scan);
Summary summarize(const std::vector<FileInfo> &files);

#endif
