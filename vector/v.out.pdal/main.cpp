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

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include <pdal/Options.hpp>
#include <pdal/PointTable.hpp>
#include <pdal/SpatialReference.hpp>
#include <pdal/StageFactory.hpp>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

extern "C" {
#include <grass/dbmi.h>
#include <grass/gis.h>
#include <grass/glocale.h>
#include <grass/gprojects.h>
#include <grass/raster.h>
#include <grass/vector.h>
}

#include "grassvectorreader.h"

using pdal::Dimension::Id;

static bool ends_with(const std::string &text, const std::string &suffix)
{
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) ==
               0;
}

/* Get name of the PDAL writer based on the file extension */
static std::string writer_from_filename(const std::string &filename)
{
    std::string lower = filename;

    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (ends_with(lower, ".copc.laz"))
        return "writers.copc";
    if (!ends_with(lower, ".las") && !ends_with(lower, ".laz"))
        G_fatal_error(
            _("Unable to determine output format of <%s>. "
              "Supported file extensions are .las, .laz, and .copc.laz."),
            filename.c_str());
    return "writers.las";
}

/* Get CRS of the current project as WKT, empty for XY projects */
static std::string project_wkt()
{
    if (G_projection() == PROJECTION_XY)
        return "";

    char *wkt = G_get_projwkt();

    if (!wkt) {
        struct Key_Value *info = G_get_projinfo();
        struct Key_Value *units = G_get_projunits();
        struct Key_Value *epsg = G_get_projepsg();

        wkt = GPJ_grass_to_wkt2(info, units, epsg, FALSE, FALSE);
        G_free_key_value(info);
        G_free_key_value(units);
        G_free_key_value(epsg);
    }
    if (!wkt)
        G_fatal_error(_("Unable to get CRS of the current project"));

    std::string result(wkt);

    G_free(wkt);
    return result;
}

/* Get number of a layer specified by an option */
static int parse_layer(struct Map_info *map, const struct Option *option)
{
    int layer = Vect_get_field_number(map, option->answer);

    if (layer < 1)
        G_fatal_error(_("Option <%s> must be an existing layer name or "
                        "a positive number, not <%s>"),
                      option->key, option->answer);
    return layer;
}

/* Create or truncate the output file */
static void create_output(const char *filename)
{
    FILE *file = fopen(filename, "wb");

    if (!file)
        G_fatal_error(_("Unable to create file <%s>: %s"), filename,
                      strerror(errno));
    fclose(file);
}

/* Error handler which removes the incomplete output file */
static void remove_output(void *filename)
{
    if (remove(static_cast<const char *>(filename)) != 0)
        G_warning(_("Unable to remove incomplete file <%s>"),
                  static_cast<const char *>(filename));
}

/* Load values of a column for all categories */
static void load_column(dbDriver *driver, struct field_info *info,
                        const char *column, const char *where, bool numeric,
                        dbCatValArray *values)
{
    int type = db_column_Ctype(driver, info->table, column);

    if (type == -1)
        G_fatal_error(_("Column <%s> not found in table <%s>"), column,
                      info->table);
    if (numeric && type != DB_C_TYPE_INT && type != DB_C_TYPE_DOUBLE)
        G_fatal_error(_("Column <%s> in table <%s> is not numeric"), column,
                      info->table);
    if (!numeric && type != DB_C_TYPE_STRING)
        G_fatal_error(_("Column <%s> in table <%s> is not a text column"),
                      column, info->table);
    if (numeric && type == DB_C_TYPE_DOUBLE)
        G_warning(_("Values will be truncated to integers (column <%s> in "
                    "table <%s>)"),
                  column, info->table);

    db_CatValArray_init(values);
    if (db_select_CatValArray(driver, info->table, info->key, column, where,
                              values) < 0)
        G_fatal_error(_("Unable to select data from table <%s>"), info->table);
}

/* Get positive number from an option */
static double parse_scale(const struct Option *option)
{
    double scale = atof(option->answer);

    if (!(scale > 0))
        G_fatal_error(_("Option <%s> must be greater than zero"), option->key);
    return scale;
}

static struct Option *define_layer_option(const char *key, const char *label)
{
    struct Option *option = G_define_standard_option(G_OPT_V_FIELD);

    option->key = key;
    option->label = label;
    option->description = _("Leave empty to not use it");
    option->answer = NULL;
    option->guisection = _("Categories");
    return option;
}

static struct Option *define_column_option(const char *key, const char *label)
{
    struct Option *option = G_define_standard_option(G_OPT_DB_COLUMN);

    option->key = key;
    option->label = label;
    option->description = NULL;
    option->required = NO;
    option->guisection = _("Columns");
    return option;
}

static struct Option *define_scale_option(const char *key, const char *label)
{
    struct Option *option = G_define_option();

    option->key = key;
    option->type = TYPE_DOUBLE;
    option->required = NO;
    option->answer = G_store("0.01");
    option->label = label;
    option->description =
        _("The scale determines how precisely the coordinates are stored,"
          " for example 0.01 preserves two decimal places");
    return option;
}

int main(int argc, char *argv[])
{
    G_gisinit(argv[0]);

    struct GModule *module = G_define_module();

    G_add_keyword(_("vector"));
    G_add_keyword(_("export"));
    G_add_keyword(_("output"));
    G_add_keyword(_("LIDAR"));
    G_add_keyword(_("points"));
    G_add_keyword(_("point cloud"));
    G_add_keyword(_("LAS"));
    module->label = _("Exports vector points to a point cloud file with PDAL.");
    module->description = _("Creates files in LAS, LAZ, and COPC formats.");

    struct Option *map_opt = G_define_standard_option(G_OPT_V_INPUT);
    map_opt->label = _("Name of input 3D vector map with points");

    struct Option *field_opt = G_define_standard_option(G_OPT_V_FIELD_ALL);
    field_opt->guisection = _("Selection");

    struct Option *output_opt = G_define_standard_option(G_OPT_F_OUTPUT);
    output_opt->label = _("Name for output point cloud file");
    output_opt->description =
        _("Format is determined by the extension (.las, .laz, or .copc.laz)");

    struct Option *cats_opt = G_define_standard_option(G_OPT_V_CATS);
    cats_opt->guisection = _("Selection");

    struct Option *where_opt = G_define_standard_option(G_OPT_DB_WHERE);
    where_opt->guisection = _("Selection");

    struct Option *return_layer_opt = define_layer_option(
        "return_layer",
        _("Layer number where return information is stored as category"));
    struct Option *class_layer_opt = define_layer_option(
        "class_layer",
        _("Layer number where class number is stored as category"));
    struct Option *rgb_layer_opt = define_layer_option(
        "rgb_layer", _("Layer number where RGB color is stored as category"));

    struct Option *return_column_opt =
        define_column_option("return_column", _("Column with return number"));
    struct Option *n_returns_column_opt = define_column_option(
        "n_returns_column", _("Column with number of returns"));
    struct Option *class_column_opt =
        define_column_option("class_column", _("Column with class number"));
    struct Option *rgb_column_opt =
        define_column_option("rgb_column", _("Column with RGB color"));
    rgb_column_opt->description = _("Color definition in R:G:B form");
    struct Option *red_column_opt =
        define_column_option("red_column", _("Column with red color"));
    struct Option *green_column_opt =
        define_column_option("green_column", _("Column with green color"));
    struct Option *blue_column_opt =
        define_column_option("blue_column", _("Column with blue color"));

    struct Option *xyscale_opt = define_scale_option(
        "las_xyscale", _("Internal scale to apply to X and Y values"));
    struct Option *zscale_opt = define_scale_option(
        "las_zscale", _("Internal scale to apply to Z values"));

    struct Flag *region_flag = G_define_flag();
    region_flag->key = 'r';
    region_flag->guisection = _("Selection");
    region_flag->description = _("Limit export to the current region");

    struct Flag *no_color_table_flag = G_define_flag();
    no_color_table_flag->key = 'w';
    no_color_table_flag->label = _("Ignore color table");
    no_color_table_flag->description =
        _("Do not export colors from the color table of the vector map");

    G_option_exclusive(return_layer_opt, return_column_opt, NULL);
    G_option_exclusive(class_layer_opt, class_column_opt, NULL);
    G_option_exclusive(rgb_layer_opt, rgb_column_opt, red_column_opt, NULL);
    G_option_collective(return_column_opt, n_returns_column_opt, NULL);
    G_option_collective(red_column_opt, green_column_opt, blue_column_opt,
                        NULL);

    if (G_parser(argc, argv))
        return EXIT_FAILURE;

    const std::string writer_name = writer_from_filename(output_opt->answer);
    pdal::StageFactory factory;
    pdal::Stage *writer = factory.createStage(writer_name);

    if (!writer)
        G_fatal_error(_("Unable to write <%s> because the PDAL library does "
                        "not provide %s"),
                      output_opt->answer, writer_name.c_str());

    ExportSettings settings;

    settings.xy_scale = parse_scale(xyscale_opt);
    settings.z_scale = parse_scale(zscale_opt);

    /* Points are read sequentially, so topology would only use memory. */
    Vect_set_open_level(1);

    struct Map_info map;

    if (Vect_open_old2(&map, map_opt->answer, "", field_opt->answer) < 0)
        G_fatal_error(_("Unable to open vector map <%s>"), map_opt->answer);
    if (!Vect_is_3d(&map))
        G_fatal_error(_("Vector map <%s> is not 3D. Use v.to.3d to convert it "
                        "to 3D."),
                      map_opt->answer);

    const struct {
        const struct Option *option;
        Id dimension;
    } column_options[] = {
        {return_column_opt, Id::ReturnNumber},
        {n_returns_column_opt, Id::NumberOfReturns},
        {class_column_opt, Id::Classification},
        {red_column_opt, Id::Red},
        {green_column_opt, Id::Green},
        {blue_column_opt, Id::Blue},
    };
    bool use_columns = rgb_column_opt->answer != NULL;
    for (const auto &item : column_options)
        use_columns = use_columns || item.option->answer;

    if (strcmp(field_opt->answer, "-1") != 0)
        settings.layer = parse_layer(&map, field_opt);
    if (settings.layer < 1 &&
        (use_columns || cats_opt->answer || where_opt->answer))
        G_fatal_error(_("Option <%s> must be set to a specific layer when "
                        "categories or attributes are used"),
                      field_opt->key);
    if (cats_opt->answer || where_opt->answer)
        settings.allowed_cats = Vect_cats_set_constraint(
            &map, settings.layer, where_opt->answer, cats_opt->answer);

    struct Cell_head region;
    struct bound_box box;

    if (region_flag->answer) {
        G_get_window(&region);
        Vect_region_box(&region, &box);
        settings.box = &box;
    }

    if (return_layer_opt->answer)
        settings.return_layer = parse_layer(&map, return_layer_opt);
    if (class_layer_opt->answer)
        settings.class_layer = parse_layer(&map, class_layer_opt);
    if (rgb_layer_opt->answer)
        settings.rgb_layer = parse_layer(&map, rgb_layer_opt);

    dbCatValArray rgb_column_values;

    if (use_columns) {
        struct field_info *info = Vect_get_field(&map, settings.layer);

        if (!info)
            G_fatal_error(_("Database connection not defined for layer <%s>"),
                          field_opt->answer);

        dbDriver *driver =
            db_start_driver_open_database(info->driver, info->database);

        if (!driver)
            G_fatal_error(_("Unable to open database <%s> by driver <%s>"),
                          info->database, info->driver);
        db_set_error_handler_driver(driver);

        for (const auto &item : column_options) {
            if (!item.option->answer)
                continue;

            ColumnDimension column;

            column.dimension = item.dimension;
            load_column(driver, info, item.option->answer, where_opt->answer,
                        true, &column.values);
            settings.columns.push_back(column);
        }
        if (rgb_column_opt->answer) {
            load_column(driver, info, rgb_column_opt->answer, where_opt->answer,
                        false, &rgb_column_values);
            settings.rgb_column_values = &rgb_column_values;
        }
        db_close_database_shutdown_driver(driver);
        Vect_destroy_field_info(info);
    }

    struct Colors color_table;

    if (!no_color_table_flag->answer && !rgb_layer_opt->answer &&
        !rgb_column_opt->answer && !red_column_opt->answer &&
        Vect_read_colors(Vect_get_name(&map), Vect_get_mapset(&map),
                         &color_table) == 1) {
        if (settings.layer > 0)
            settings.color_table = &color_table;
        else
            G_warning(_("Color table of <%s> is not used because option <%s> "
                        "is not set to a specific layer"),
                      map_opt->answer, field_opt->key);
    }

    GrassVectorReader reader(&map, settings);

    if (!reader.error().empty())
        G_fatal_error("%s", reader.error().c_str());
    if (!reader.has_point()) {
        /* The COPC writer in PDAL does not create a file without points. */
        if (writer_name == "writers.copc")
            G_fatal_error(_("No points selected, unable to create an empty "
                            "COPC file"));
        G_warning(_("No points selected, the output file will be empty"));
    }

    pdal::Options options;

    options.add("filename", output_opt->answer);
    const std::string wkt = project_wkt();
    if (!wkt.empty())
        options.add("a_srs", wkt);
    options.add("scale_x", settings.xy_scale);
    options.add("scale_y", settings.xy_scale);
    options.add("scale_z", settings.z_scale);
    options.add("offset_x", reader.offset_x());
    options.add("offset_y", reader.offset_y());
    options.add("offset_z", reader.offset_z());
    if (writer_name == "writers.las") {
        /* Version 1.4 and point formats 6 and 7 (with RGB) support more
         * classes and returns than the older ones. COPC always uses them. */
        options.add("minor_version", 4);
        options.add("dataformat_id", reader.has_color() ? 7 : 6);
    }

    /* Creating the file here, not only in PDAL, makes sure that a file which
     * cannot be written to is never removed by the error handler. */
    create_output(output_opt->answer);
    G_add_error_handler(remove_output, output_opt->answer);

    try {
        /* The LAS writer would leave its file open if this failed there. */
        if (!wkt.empty())
            pdal::SpatialReference(wkt).getWKT1();

        writer->setOptions(options);
        writer->setInput(reader);
        if (writer->pipelineStreamable()) {
            pdal::FixedPointTable table(10000);

            writer->prepare(table);
            writer->execute(table);
        }
        else {
            pdal::PointTable table;

            writer->prepare(table);
            writer->execute(table);
        }
    }
    catch (const std::exception &err) {
        if (reader.error().empty())
            G_fatal_error(_("PDAL error while writing <%s>: %s"),
                          output_opt->answer, err.what());
    }
    if (!reader.error().empty())
        G_fatal_error("%s", reader.error().c_str());

    Vect_close(&map);

    G_message(n_("%llu point exported to <%s>", "%llu points exported to <%s>",
                 reader.n_exported()),
              static_cast<unsigned long long>(reader.n_exported()),
              output_opt->answer);

    return EXIT_SUCCESS;
}
