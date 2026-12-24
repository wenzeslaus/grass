/****************************************************************************
 *
 * MODULE:       m.pdal.info
 * PURPOSE:      Printing of point cloud metadata
 * AUTHOR(S):    Vaclav Petras
 * SPDX-FileCopyrightText: 2026 Vaclav Petras
 * SPDX-FileCopyrightText: GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 *****************************************************************************/

#include <cstdio>
#include <string>

extern "C" {
#include <grass/gis.h>
#include <grass/gjson.h>
#include <grass/glocale.h>
}

#include "print.h"

/* The LAS header fields are recognized by names which PDAL gives them in the
 * metadata of the reader, so this works for all readers of LAS-based formats
 * (LAS, LAZ, and COPC). */
static bool has_las_header(const FileInfo &info)
{
    return info.metadata.findChild("dataformat_id").valid();
}

static std::string metadata_text(const FileInfo &info, const std::string &name)
{
    return info.metadata.findChild(name).value();
}

static std::string las_version(const FileInfo &info)
{
    return metadata_text(info, "major_version") + "." +
           metadata_text(info, "minor_version");
}

static void print_plain_extent(const char *title, const pdal::BOX3D &extent)
{
    fprintf(stdout, "%s\n", title);
    if (!extent_is_known(extent)) {
        fprintf(stdout, "  %s\n", _("not available"));
        return;
    }
    fprintf(stdout, "  %s %.15g\n", _("North:"), extent.maxy);
    fprintf(stdout, "  %s %.15g\n", _("South:"), extent.miny);
    fprintf(stdout, "  %s %.15g\n", _("East:"), extent.maxx);
    fprintf(stdout, "  %s %.15g\n", _("West:"), extent.minx);
    fprintf(stdout, "  %s %.15g\n", _("Top:"), extent.maxz);
    fprintf(stdout, "  %s %.15g\n", _("Bottom:"), extent.minz);
}

static void print_plain_crs(const FileInfo &info)
{
    if (info.crs_wkt.empty()) {
        fprintf(stdout, "%s %s\n", _("CRS:"), _("not available"));
        return;
    }
    fprintf(stdout, "%s %s\n", _("CRS:"), info.crs_name.c_str());
    if (!info.crs_horizontal_code.empty())
        fprintf(stdout, "%s %s\n", _("Horizontal CRS code:"),
                info.crs_horizontal_code.c_str());
    fprintf(stdout, "%s %s\n", _("CRS matches the project:"),
            info.crs_match == CrsMatch::Yes ? _("yes") : _("no"));
}

static void print_plain_las(const FileInfo &info)
{
    fprintf(stdout, "%s %s\n", _("LAS version:"), las_version(info).c_str());
    fprintf(stdout, "%s %s\n", _("LAS point format:"),
            metadata_text(info, "dataformat_id").c_str());
    fprintf(stdout, "%s %s\n", _("Compressed:"),
            metadata_text(info, "compressed") == "true" ? _("yes") : _("no"));
    fprintf(stdout, "%s %s, %s, %s\n", _("Scale (X, Y, Z):"),
            metadata_text(info, "scale_x").c_str(),
            metadata_text(info, "scale_y").c_str(),
            metadata_text(info, "scale_z").c_str());
    fprintf(stdout, "%s %s, %s, %s\n", _("Offset (X, Y, Z):"),
            metadata_text(info, "offset_x").c_str(),
            metadata_text(info, "offset_y").c_str(),
            metadata_text(info, "offset_z").c_str());
    fprintf(stdout, "%s %s\n", _("Global encoding:"),
            metadata_text(info, "global_encoding").c_str());
    fprintf(stdout, "%s %s\n", _("Generating system:"),
            metadata_text(info, "system_id").c_str());
    fprintf(stdout, "%s %s\n", _("Generating software:"),
            metadata_text(info, "software_id").c_str());
    fprintf(stdout, "%s %s\n", _("Creation year:"),
            metadata_text(info, "creation_year").c_str());
    fprintf(stdout, "%s %s\n", _("Creation day of year:"),
            metadata_text(info, "creation_doy").c_str());
}

void print_plain(const std::vector<FileInfo> &files, const Summary &summary)
{
    for (const FileInfo &info : files) {
        fprintf(stdout, "%s %s\n", _("File:"), info.path.c_str());
        fprintf(stdout, "%s %s\n", _("PDAL reader:"), info.reader.c_str());
        fprintf(stdout, "%s %llu\n", _("Points:"),
                (unsigned long long)info.points);
        print_plain_crs(info);
        print_plain_extent(_("Extent:"), info.extent);
        if (info.reprojected)
            print_plain_extent(_("Extent in the CRS of the project:"),
                               info.project_extent);
        fprintf(stdout, "%s ", _("Dimensions:"));
        const char *separator = "";
        for (const std::string &name : info.dimensions) {
            fprintf(stdout, "%s%s", separator, name.c_str());
            separator = ", ";
        }
        fprintf(stdout, "\n");
        if (has_las_header(info))
            print_plain_las(info);
        fprintf(stdout, "\n");
    }
    if (files.size() > 1) {
        fprintf(stdout, "%s %zu\n", _("Number of files:"), files.size());
        fprintf(stdout, "%s %llu\n", _("Points in all files:"),
                (unsigned long long)summary.points);
        print_plain_extent(_("Extent of all files in the CRS of the project:"),
                           summary.project_extent);
    }
    fflush(stdout);
}

/* Print only numbers, so that the output can be safely evaluated by shell
 * regardless of the content of the files.
 *
 * Unlike in the other formats, missing extent is an error because it cannot be
 * represented by a number and a script would continue with an incomplete set of
 * variables. */
void print_shell(const std::vector<FileInfo> &files, const Summary &summary)
{
    const pdal::BOX3D &extent = summary.project_extent;

    if (!extent_is_known(extent))
        G_fatal_error(_("Extent is not available"));
    fprintf(stdout, "files=%zu\n", files.size());
    fprintf(stdout, "points=%llu\n", (unsigned long long)summary.points);
    fprintf(stdout, "n=%.15g\n", extent.maxy);
    fprintf(stdout, "s=%.15g\n", extent.miny);
    fprintf(stdout, "e=%.15g\n", extent.maxx);
    fprintf(stdout, "w=%.15g\n", extent.minx);
    fprintf(stdout, "t=%.15g\n", extent.maxz);
    fprintf(stdout, "b=%.15g\n", extent.minz);
    fflush(stdout);
}

static G_JSON_Value *create_json_object()
{
    G_JSON_Value *value = G_json_value_init_object();

    if (!value)
        G_fatal_error(_("Failed to initialize JSON object. Out of memory?"));
    return value;
}

static G_JSON_Value *create_json_array()
{
    G_JSON_Value *value = G_json_value_init_array();

    if (!value)
        G_fatal_error(_("Failed to initialize JSON array. Out of memory?"));
    return value;
}

/* Set string or null if the text is empty or cannot be in JSON because it is
 * not in UTF-8 which happens for file names and text in file headers. */
static void set_json_text(G_JSON_Object *object, const char *key,
                          const std::string &text)
{
    if (text.empty() ||
        G_json_object_set_string(object, key, text.c_str()) != G_JSONSuccess)
        G_json_object_set_null(object, key);
}

/* Set number or null if the metadata item does not exist. */
static void set_json_metadata_number(G_JSON_Object *object, const char *key,
                                     const FileInfo &info,
                                     const std::string &name)
{
    pdal::MetadataNode node = info.metadata.findChild(name);

    if (node.valid())
        G_json_object_set_number(object, key, node.value<double>());
    else
        G_json_object_set_null(object, key);
}

static void set_json_extent(G_JSON_Object *object, const char *key,
                            const pdal::BOX3D &extent)
{
    if (!extent_is_known(extent)) {
        G_json_object_set_null(object, key);
        return;
    }
    G_JSON_Value *value = create_json_object();
    G_JSON_Object *extent_object = G_json_object(value);

    G_json_object_set_number(extent_object, "north", extent.maxy);
    G_json_object_set_number(extent_object, "south", extent.miny);
    G_json_object_set_number(extent_object, "east", extent.maxx);
    G_json_object_set_number(extent_object, "west", extent.minx);
    G_json_object_set_number(extent_object, "top", extent.maxz);
    G_json_object_set_number(extent_object, "bottom", extent.minz);
    G_json_object_set_value(object, key, value);
}

static void set_json_crs(G_JSON_Object *object, const FileInfo &info)
{
    if (info.crs_wkt.empty()) {
        G_json_object_set_null(object, "crs");
        return;
    }
    G_JSON_Value *value = create_json_object();
    G_JSON_Object *crs = G_json_object(value);

    set_json_text(crs, "name", info.crs_name);
    set_json_text(crs, "horizontal_code", info.crs_horizontal_code);
    set_json_text(crs, "wkt", info.crs_wkt);
    G_json_object_set_boolean(crs, "matches_project",
                              info.crs_match == CrsMatch::Yes);
    G_json_object_set_value(object, "crs", value);
}

/* Set object with keys x, y, and z from metadata items named with a prefix. */
static void set_json_xyz(G_JSON_Object *object, const char *key,
                         const FileInfo &info, const std::string &prefix)
{
    G_JSON_Value *value = create_json_object();

    for (const char *axis : {"x", "y", "z"})
        set_json_metadata_number(G_json_object(value), axis, info,
                                 prefix + axis);
    G_json_object_set_value(object, key, value);
}

static void set_json_las(G_JSON_Object *object, const FileInfo &info)
{
    if (!has_las_header(info)) {
        G_json_object_set_null(object, "las");
        return;
    }
    G_JSON_Value *value = create_json_object();
    G_JSON_Object *las = G_json_object(value);

    set_json_text(las, "version", las_version(info));
    set_json_metadata_number(las, "point_format", info, "dataformat_id");
    G_json_object_set_boolean(las, "compressed",
                              metadata_text(info, "compressed") == "true");
    set_json_xyz(las, "scale", info, "scale_");
    set_json_xyz(las, "offset", info, "offset_");
    set_json_metadata_number(las, "global_encoding", info, "global_encoding");
    set_json_text(las, "system_id", metadata_text(info, "system_id"));
    set_json_text(las, "software_id", metadata_text(info, "software_id"));
    set_json_metadata_number(las, "creation_year", info, "creation_year");
    set_json_metadata_number(las, "creation_day_of_year", info, "creation_doy");
    G_json_object_set_value(object, "las", value);
}

void print_json(const std::vector<FileInfo> &files, const Summary &summary)
{
    G_JSON_Value *root_value = create_json_object();
    G_JSON_Object *root = G_json_object(root_value);
    G_JSON_Value *files_value = create_json_array();

    for (const FileInfo &info : files) {
        G_JSON_Value *file_value = create_json_object();
        G_JSON_Object *file = G_json_object(file_value);

        set_json_text(file, "file", info.path);
        set_json_text(file, "reader", info.reader);
        G_json_object_set_number(file, "points", (double)info.points);
        G_json_object_set_boolean(file, "scanned", info.scanned);
        set_json_crs(file, info);
        set_json_extent(file, "extent", info.extent);
        set_json_extent(file, "project_extent", info.project_extent);
        G_json_object_set_boolean(file, "reprojected", info.reprojected);

        G_JSON_Value *dimensions = create_json_array();
        for (const std::string &name : info.dimensions)
            G_json_array_append_string(G_json_array(dimensions), name.c_str());
        G_json_object_set_value(file, "dimensions", dimensions);

        set_json_las(file, info);
        G_json_array_append_value(G_json_array(files_value), file_value);
    }
    G_json_object_set_number(root, "points", (double)summary.points);
    set_json_extent(root, "project_extent", summary.project_extent);
    G_json_object_set_value(root, "files", files_value);

    char *text = G_json_serialize_to_string_pretty(root_value);
    if (!text)
        G_fatal_error(_("Failed to serialize JSON to pretty format."));
    puts(text);
    fflush(stdout);
    G_json_free_serialized_string(text);
    G_json_value_free(root_value);
}
