/****************************************************************************
 *
 * MODULE:    r3.in.pdal
 *
 * AUTHOR(S): Vaclav Petras
 *            Based on r3.in.lidar and r.in.pdal
 *
 * PURPOSE:   Imports point clouds to a 3D raster map using aggregate
 *            statistics.
 *
 * SPDX-FileCopyrightText: 2016-2026 Vaclav Petras
 * SPDX-FileCopyrightText: GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 *****************************************************************************/

#include <cstdlib>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include <pdal/Options.hpp>
#include <pdal/PointLayout.hpp>
#include <pdal/PointTable.hpp>
#include <pdal/SpatialReference.hpp>
#include <pdal/StageFactory.hpp>
#include <pdal/filters/MergeFilter.hpp>
#include <pdal/filters/ReprojectionFilter.hpp>
#include <pdal/pdal_features.hpp>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

extern "C" {
#include <grass/gis.h>
#include <grass/glocale.h>
#include <grass/raster.h>
#include <grass/raster3d.h>
#include <grass/segment.h>
}

#include "grasslidarfilter.h"
#include "grassraster3dwriter.h"

extern "C" {
#include "filters.h"
#include "point_binning3d.h"
#include "projection.h"
#include "rast_segment.h"
#include "string_list.h"
}

// The nosrs option of the LAS reader was added in PDAL 2.4.3.
#if PDAL_VERSION_MAJOR > 2 ||                              \
    (PDAL_VERSION_MAJOR == 2 && PDAL_VERSION_MINOR > 4) || \
    (PDAL_VERSION_MAJOR == 2 && PDAL_VERSION_MINOR == 4 && \
     PDAL_VERSION_PATCH >= 3)
#define LAS_READER_HAS_NOSRS 1
#endif

// Number of points PDAL keeps in memory at once
#define POINT_TABLE_CAPACITY 10000

// Return PDAL name for a value of the dimension option.
static std::string pdal_dimension_name(const std::string &name)
{
    if (name == "z")
        return "Z";
    if (name == "number")
        return "ReturnNumber";
    if (name == "returns")
        return "NumberOfReturns";
    if (name == "direction")
        return "ScanDirectionFlag";
    if (name == "angle")
        return "ScanAngleRank";
    if (name == "class")
        return "Classification";
    if (name == "source")
        return "PointSourceId";
    return "Intensity";
}

// Check that a file has all dimensions needed for the computation.
//
// PDAL gives zeros for dimensions which are missing only in some of the files.
static void check_dimensions(const pdal::PointLayoutPtr layout,
                             const std::vector<std::string> &names,
                             const char *infile)
{
    for (const std::string &name : names) {
        if (layout->findDim(name) == pdal::Dimension::Id::Unknown)
            G_fatal_error(_("Points in '%s' do not have dimension <%s>."),
                          infile, name.c_str());
    }
}

// Return true if the CRS of a file is the same as the CRS of the project.
//
// Ends with an error if the CRS does not match and the points cannot be
// reprojected.
static bool crs_matches_project(const pdal::SpatialReference &srs,
                                const char *infile)
{
    if (G_projection() == PROJECTION_XY) {
        if (srs.empty())
            return true;
        G_fatal_error(_("The current project has no coordinate reference system"
                        " (CRS), but '%s' has one. Use the -o flag to import"
                        " the points without reprojection."),
                      infile);
    }
    if (srs.empty())
        G_fatal_error(_("Coordinate reference system (CRS) of '%s' is not"
                        " defined. Use input_srs to provide it or the -o flag"
                        " if it is the CRS of the current project."),
                      infile);
    return is_wkt_projection_same_as_loc(srs.getWKT().c_str());
}

// Check that names of the requested outputs are legal and unique.
//
// The parser checks only whether the maps exist. Without this check, a wrong
// name would be found only after reading all the points.
static void check_output_names(const std::vector<const struct Option *> &opts)
{
    std::map<std::string, const char *> keys;

    for (const struct Option *opt : opts) {
        if (!opt->answer)
            continue;
        // Names can be given with the current mapset.
        std::string name = opt->answer;
        std::string::size_type at = name.find('@');
        if (at != std::string::npos) {
            if (name.substr(at + 1) != G_mapset())
                G_fatal_error(
                    _("Output map <%s> is not in the current mapset."),
                    opt->answer);
            name.resize(at);
        }
        if (name.size() >= GNAME_MAX || G_legal_filename(name.c_str()) < 0)
            G_fatal_error(_("<%s> is an illegal name for a 3D raster map."),
                          name.c_str());
        auto inserted = keys.emplace(name, opt->key);
        if (!inserted.second)
            G_fatal_error(_("Options <%s> and <%s> need different map names."),
                          inserted.first->second, opt->key);
    }
}

int main(int argc, char *argv[])
{
    G_gisinit(argv[0]);

    struct GModule *module = G_define_module();

    G_add_keyword(_("raster3d"));
    G_add_keyword(_("import"));
    G_add_keyword(_("LIDAR"));
    G_add_keyword(_("statistics"));
    G_add_keyword(_("conversion"));
    G_add_keyword(_("aggregation"));
    G_add_keyword(_("binning"));
    module->label = _("Creates a 3D raster map from a point cloud using"
                      " univariate statistics.");
    module->description = _("Imports LAS, LAZ, COPC, and other formats"
                            " supported by PDAL.");

    struct Option *input_opt = G_define_standard_option(G_OPT_F_BIN_INPUT);
    input_opt->required = NO;
    input_opt->label = _("Name of input point cloud file");
    input_opt->description =
        _("File in LAS, LAZ, COPC, or another format supported by PDAL");
    input_opt->guisection = _("Input");

    struct Option *file_list_opt = G_define_standard_option(G_OPT_F_INPUT);
    file_list_opt->key = "file";
    file_list_opt->label = _("File containing names of input files");
    file_list_opt->description = _("One name of a point cloud file per line");
    file_list_opt->required = NO;
    file_list_opt->guisection = _("Input");

    struct Option *n_output_opt = G_define_standard_option(G_OPT_R3_OUTPUT);
    n_output_opt->key = "n";
    n_output_opt->required = NO;
    n_output_opt->label = _("Count of points per 3D cell");
    n_output_opt->guisection = _("Output");

    struct Option *sum_output_opt = G_define_standard_option(G_OPT_R3_OUTPUT);
    sum_output_opt->key = "sum";
    sum_output_opt->required = NO;
    sum_output_opt->label = _("Sum of point values per 3D cell");
    sum_output_opt->guisection = _("Output");

    struct Option *mean_output_opt = G_define_standard_option(G_OPT_R3_OUTPUT);
    mean_output_opt->key = "mean";
    mean_output_opt->required = NO;
    mean_output_opt->label = _("Mean of point values per 3D cell");
    mean_output_opt->guisection = _("Output");

    struct Option *prop_n_output_opt =
        G_define_standard_option(G_OPT_R3_OUTPUT);
    prop_n_output_opt->key = "proportional_n";
    prop_n_output_opt->required = NO;
    prop_n_output_opt->label = _("3D raster map of proportional point count");
    prop_n_output_opt->description =
        _("Point count per 3D cell divided by point count per vertical"
          " column");
    prop_n_output_opt->guisection = _("Proportional output");

    struct Option *prop_sum_output_opt =
        G_define_standard_option(G_OPT_R3_OUTPUT);
    prop_sum_output_opt->key = "proportional_sum";
    prop_sum_output_opt->required = NO;
    prop_sum_output_opt->label =
        _("3D raster map of proportional sum of values");
    prop_sum_output_opt->description =
        _("Sum of values per 3D cell divided by sum of values per"
          " vertical column");
    prop_sum_output_opt->guisection = _("Proportional output");

    struct Option *dimension_opt = G_define_option();
    dimension_opt->key = "dimension";
    dimension_opt->type = TYPE_STRING;
    dimension_opt->required = NO;
    dimension_opt->label =
        _("Dimension (variable) to use for sum, mean, and proportional_sum");
    dimension_opt->options =
        "z,intensity,number,returns,direction,angle,class,source";
    dimension_opt->answer = const_cast<char *>("intensity");
    dimension_opt->guisection = _("Selection");
    G_asprintf((char **)&(dimension_opt->descriptions),
               "z;%s;"
               "intensity;%s;"
               "number;%s;"
               "returns;%s;"
               "direction;%s;"
               "angle;%s;"
               "class;%s;"
               "source;%s",
               _("Z coordinate"),
               /* GTC: LAS LiDAR point property */
               _("Intensity"),
               /* GTC: LAS LiDAR point property */
               _("Return number"),
               /* GTC: LAS LiDAR point property */
               _("Number of returns"),
               /* GTC: LAS LiDAR point property */
               _("Scan direction"),
               /* GTC: LAS LiDAR point property */
               _("Scan angle"),
               /* GTC: LAS LiDAR point property */
               _("Point class value"),
               /* GTC: LAS LiDAR point property */
               _("Source ID"));

    struct Option *user_dimension_opt = G_define_option();
    user_dimension_opt->key = "user_dimension";
    user_dimension_opt->type = TYPE_STRING;
    user_dimension_opt->required = NO;
    user_dimension_opt->label =
        _("Custom dimension (variable) to use instead of dimension");
    user_dimension_opt->description = _("PDAL dimension name");
    user_dimension_opt->guisection = _("Selection");

    struct Option *return_filter_opt = G_define_option();
    return_filter_opt->key = "return_filter";
    return_filter_opt->type = TYPE_STRING;
    return_filter_opt->required = NO;
    return_filter_opt->label = _("Only import points of selected return type");
    return_filter_opt->description =
        _("If not specified, all points are imported");
    return_filter_opt->options = "first,last,mid";
    return_filter_opt->guisection = _("Selection");

    struct Option *class_filter_opt = G_define_option();
    class_filter_opt->key = "class_filter";
    class_filter_opt->type = TYPE_INTEGER;
    class_filter_opt->multiple = YES;
    class_filter_opt->required = NO;
    class_filter_opt->label = _("Only import points of selected class(es)");
    class_filter_opt->description =
        _("Input is comma separated integers. "
          "If not specified, all points are imported.");
    class_filter_opt->guisection = _("Selection");

    struct Option *irange_opt = G_define_option();
    irange_opt->key = "irange";
    irange_opt->type = TYPE_DOUBLE;
    irange_opt->required = NO;
    irange_opt->key_desc = "min,max";
    irange_opt->label = _("Filter range for intensity values (min,max)");
    irange_opt->description = _("Applied after scaling the intensity");
    irange_opt->guisection = _("Selection");

    struct Option *iscale_opt = G_define_option();
    iscale_opt->key = "iscale";
    iscale_opt->type = TYPE_DOUBLE;
    iscale_opt->required = NO;
    iscale_opt->answer = const_cast<char *>("1.0");
    iscale_opt->description = _("Scale to apply to intensity values");
    iscale_opt->guisection = _("Transform");

    struct Option *zscale_opt = G_define_option();
    zscale_opt->key = "zscale";
    zscale_opt->type = TYPE_DOUBLE;
    zscale_opt->required = NO;
    zscale_opt->answer = const_cast<char *>("1.0");
    zscale_opt->description = _("Scale to apply to Z data");
    zscale_opt->guisection = _("Transform");

    struct Option *base_raster_opt = G_define_standard_option(G_OPT_R_INPUT);
    base_raster_opt->key = "base_raster";
    base_raster_opt->required = NO;
    base_raster_opt->label = _("Subtract raster values from the Z coordinates");
    base_raster_opt->description = _("The scale for Z is applied beforehand");
    base_raster_opt->guisection = _("Transform");

    struct Flag *base_rast_res_flag = G_define_flag();
    base_rast_res_flag->key = 'd';
    base_rast_res_flag->label =
        _("Use base raster resolution instead of computational region");
    base_rast_res_flag->description =
        _("For getting values from base raster, use its actual"
          " resolution instead of computational region resolution");
    base_rast_res_flag->guisection = _("Transform");

    struct Option *input_srs_opt = G_define_option();
    input_srs_opt->key = "input_srs";
    input_srs_opt->type = TYPE_STRING;
    input_srs_opt->required = NO;
    input_srs_opt->label =
        _("Input dataset projection (WKT or EPSG, e.g. EPSG:4326)");
    input_srs_opt->description =
        _("Override input dataset coordinate system using EPSG code"
          " or WKT definition");
    input_srs_opt->guisection = _("Projection");

    struct Flag *over_flag = G_define_flag();
    over_flag->key = 'o';
    over_flag->label =
        _("Override projection check (use current project's CRS)");
    over_flag->description =
        _("Assume that the dataset has the same coordinate reference system as "
          "the current project");
    over_flag->guisection = _("Projection");

    G_option_required(input_opt, file_list_opt, NULL);
    G_option_exclusive(input_opt, file_list_opt, NULL);
    G_option_required(n_output_opt, sum_output_opt, mean_output_opt,
                      prop_n_output_opt, prop_sum_output_opt, NULL);
    G_option_exclusive(dimension_opt, user_dimension_opt, NULL);
    G_option_requires(base_rast_res_flag, base_raster_opt, NULL);
    G_option_exclusive(input_srs_opt, over_flag, NULL);

    if (G_parser(argc, argv))
        return EXIT_FAILURE;

    check_output_names({n_output_opt, sum_output_opt, mean_output_opt,
                        prop_n_output_opt, prop_sum_output_opt});
    if (input_srs_opt->answer && G_projection() == PROJECTION_XY)
        G_fatal_error(_("Option <%s> cannot be used because the current project"
                        " has no coordinate reference system (CRS)."),
                      input_srs_opt->key);

    struct StringList infiles;

    if (file_list_opt->answer)
        string_list_from_file(&infiles, file_list_opt->answer);
    else
        string_list_from_one_item(&infiles, input_opt->answer);
    if (infiles.num_items == 0)
        G_fatal_error(_("File '%s' does not contain any file names."),
                      file_list_opt->answer);

    double irange_min, irange_max;
    bool use_irange =
        range_filter_from_option(irange_opt, &irange_min, &irange_max);
    struct ReturnFilter return_filter;
    bool use_return_filter = return_filter_create_from_string(
        &return_filter, return_filter_opt->answer);
    struct ClassFilter class_filter;
    bool use_class_filter = class_filter_create_from_strings(
        &class_filter, class_filter_opt->answers);
    double zscale = atof(zscale_opt->answer);
    double iscale = atof(iscale_opt->answer);

    Rast3d_init_defaults();
    Rast3d_set_error_fun(Rast3d_fatal_error_noargs);

    struct BinningOutputs outputs;
    outputs.n = n_output_opt->answer;
    outputs.sum = sum_output_opt->answer;
    outputs.mean = mean_output_opt->answer;
    outputs.proportional_n = prop_n_output_opt->answer;
    outputs.proportional_sum = prop_sum_output_opt->answer;

    struct PointBinning3D binning;
    Rast3d_get_window(&binning.region);
    point_binning3d_allocate(&binning, &outputs);
    const RASTER3D_Region &region = binning.region;

    std::string value_dimension;
    std::vector<std::string> needed_dimensions = {"X", "Y", "Z"};

    if (point_binning3d_uses_values(&binning)) {
        value_dimension = user_dimension_opt->answer
                              ? user_dimension_opt->answer
                              : pdal_dimension_name(dimension_opt->answer);
        needed_dimensions.push_back(value_dimension);
    }
    else {
        // The count is zero for the default value.
        for (const struct Option *opt : {dimension_opt, user_dimension_opt})
            if (opt->count > 0)
                G_warning(_("Option <%s> is ignored because the requested"
                            " outputs do not use values of points."),
                          opt->key);
    }
    if (use_irange)
        needed_dimensions.push_back("Intensity");
    if (use_return_filter) {
        needed_dimensions.push_back("ReturnNumber");
        needed_dimensions.push_back("NumberOfReturns");
    }
    if (use_class_filter)
        needed_dimensions.push_back("Classification");

    pdal::SpatialReference input_srs;
    if (input_srs_opt->answer) {
        try {
            input_srs.set(input_srs_opt->answer);
        }
        catch (const std::exception &err) {
            G_fatal_error(_("Invalid value of option <%s>: %s"),
                          input_srs_opt->key, err.what());
        }
    }

    // Stages created by the factory are destroyed with the factory.
    pdal::StageFactory factory;
    pdal::MergeFilter merge_filter;
    bool need_to_reproject = false;
    bool bounds_pushed_to_reader = false;

    for (int i = 0; i < infiles.num_items; i++) {
        const char *infile = infiles.items[i];

        std::string driver = pdal::StageFactory::inferReaderDriver(infile);
        if (driver.empty())
            G_fatal_error(_("Cannot determine input file type of '%s'."),
                          infile);
        pdal::Stage *reader = factory.createStage(driver);
        if (!reader)
            G_fatal_error(
                _("PDAL reader creation failed, a wrong format of '%s'."),
                infile);

        pdal::Options reader_opts;
        reader_opts.add("filename", std::string(infile));
#ifdef LAS_READER_HAS_NOSRS
        // Allow for files with a CRS which is not valid.
        if (over_flag->answer && driver == "readers.las")
            reader_opts.add("nosrs", true);
#endif
        reader->setOptions(reader_opts);

        // The dimensions and CRS are available only after prepare.
        pdal::PointTable table;
        pdal::SpatialReference srs;
        try {
            reader->prepare(table);
            srs = input_srs_opt->answer ? input_srs
                                        : reader->getSpatialReference();
        }
        catch (const std::exception &err) {
            G_fatal_error(_("PDAL error while reading '%s': %s"), infile,
                          err.what());
        }
        check_dimensions(table.layout(), needed_dimensions, infile);

        // With the -o flag, the CRS is assumed to match the project's CRS.
        bool crs_match = over_flag->answer || crs_matches_project(srs, infile);
        if (!crs_match)
            need_to_reproject = true;

        // Let the COPC octree skip nodes outside of the region. The region
        // is in the project's CRS, so this applies only when the CRS of the
        // file matches.
        if (crs_match && driver == "readers.copc") {
            std::ostringstream bounds;
            bounds << std::setprecision(17) << "([" << region.west << ", "
                   << region.east << "], [" << region.south << ", "
                   << region.north << "])";
            pdal::Options bounds_opts;
            bounds_opts.add("bounds", bounds.str());
            reader->addOptions(bounds_opts);
            bounds_pushed_to_reader = true;
        }
        merge_filter.setInput(*reader);
    }
    if (over_flag->answer)
        G_important_message(_("Overriding projection check and assuming"
                              " that the CRS of input matches"
                              " the project's CRS"));

    pdal::Stage *last_stage = &merge_filter;
    pdal::ReprojectionFilter reprojection_filter;

    if (need_to_reproject) {
        G_message(_("Reprojecting the input to the project's CRS"));
        char *project_wkt = location_projection_as_wkt(false);
        if (!project_wkt)
            G_fatal_error(_("Unable to get the CRS of the current project."));

        pdal::Options reprojection_opts;
        if (input_srs_opt->answer)
            reprojection_opts.add("in_srs", input_srs.getWKT());
        reprojection_opts.add("out_srs", std::string(project_wkt));
        reprojection_filter.setOptions(reprojection_opts);
        reprojection_filter.setInput(*last_stage);
        last_stage = &reprojection_filter;
    }

    SEGMENT base_segment;
    RASTER_MAP_TYPE base_raster_type;
    struct Cell_head base_region;

    GrassLidarFilter grass_filter;
    GrassRaster3dWriter binning_writer;

    if (base_raster_opt->answer) {
        if (base_rast_res_flag->answer) {
            // Read the raster in its actual extent and resolution.
            Rast_get_cellhd(base_raster_opt->answer, "", &base_region);
            Rast_set_input_window(&base_region);
        }
        else {
            Rast_get_input_window(&base_region);
        }
        rast_segment_open(&base_segment, base_raster_opt->answer,
                          &base_raster_type);
        grass_filter.set_base_raster(&base_segment, &base_region,
                                     base_raster_type);
        binning_writer.set_base_raster(&base_segment, &base_region,
                                       base_raster_type);
    }

    grass_filter.set_spatial_filter(region.west, region.east, region.south,
                                    region.north);
    if (use_irange)
        grass_filter.set_irange_filter(irange_min, irange_max);
    if (use_return_filter)
        grass_filter.set_return_filter(return_filter);
    if (use_class_filter)
        grass_filter.set_class_filter(class_filter);
    grass_filter.set_intensity_scale(iscale);
    grass_filter.setInput(*last_stage);

    binning_writer.set_binning(&binning);
    binning_writer.set_z_scale(zscale);
    binning_writer.setInput(grass_filter);

    G_message(_("Reading points..."));

    // Output maps are created only after all points are read, so an error
    // here does not leave anything behind.
    pdal::FixedPointTable point_table(POINT_TABLE_CAPACITY);
    try {
        binning_writer.prepare(point_table);
        if (!value_dimension.empty()) {
            pdal::Dimension::Id dim =
                point_table.layout()->findDim(value_dimension);
            binning_writer.dim_to_import(
                dim, dim == pdal::Dimension::Id::Intensity ? iscale : 1);
        }
        binning_writer.execute(point_table);
    }
    catch (const std::exception &err) {
        // Closing removes the temporary file.
        if (base_raster_opt->answer)
            Segment_close(&base_segment);
        G_fatal_error(_("PDAL error: %s"), err.what());
    }

    if (base_raster_opt->answer)
        Segment_close(&base_segment);

    point_binning3d_write(&binning, &outputs,
                          file_list_opt->answer ? file_list_opt->answer
                                                : input_opt->answer);
    point_binning3d_free(&binning);
    string_list_free(&infiles);

    gpoint_count n_outside =
        grass_filter.num_spatially_filtered() + binning_writer.num_outside();
    // The filter does not have a counter for points without a base raster
    // value.
    gpoint_count n_without_base =
        grass_filter.num_processed() - grass_filter.num_passed() -
        grass_filter.num_spatially_filtered() -
        grass_filter.num_irange_filtered() -
        grass_filter.num_return_filtered() - grass_filter.num_class_filtered();

    if (n_outside && bounds_pushed_to_reader)
        G_message(_("Points outside of the 3D region (excluding those skipped"
                    " by the spatial index of the input): %llu"),
                  (unsigned long long)n_outside);
    else if (n_outside)
        G_message(_("Points outside of the 3D region: %llu"),
                  (unsigned long long)n_outside);
    if (n_without_base)
        G_message(_("Points without a value in the base raster: %llu"),
                  (unsigned long long)n_without_base);
    if (use_irange)
        G_message(_("Points filtered out by intensity: %llu"),
                  (unsigned long long)grass_filter.num_irange_filtered());
    if (use_return_filter)
        G_message(_("Points filtered out by return: %llu"),
                  (unsigned long long)grass_filter.num_return_filtered());
    if (use_class_filter)
        G_message(_("Points filtered out by class: %llu"),
                  (unsigned long long)grass_filter.num_class_filtered());
    if (!binning_writer.num_inside())
        G_warning(_("No points were found in the 3D region. Check its extent"
                    " including top and bottom."));
    G_done_msg(_("Points in the 3D raster: %llu"),
               (unsigned long long)binning_writer.num_inside());

    return EXIT_SUCCESS;
}
