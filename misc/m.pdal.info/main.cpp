/****************************************************************************
 *
 * MODULE:       m.pdal.info
 * AUTHOR(S):    Vaclav Petras
 * PURPOSE:      Prints metadata of point cloud files which PDAL can read
 * SPDX-FileCopyrightText: 2026 Vaclav Petras
 * SPDX-FileCopyrightText: GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 *****************************************************************************/

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

extern "C" {
#include <grass/gis.h>
#include <grass/glocale.h>
}

#include "info.h"
#include "print.h"

/* Read names of files from a text file with one name per line. */
static std::vector<std::string> read_file_list(const char *list_file)
{
    std::vector<std::string> paths;
    std::ifstream stream(list_file);

    if (!stream)
        G_fatal_error(_("Unable to open file '%s'"), list_file);
    std::string line;
    while (std::getline(stream, line)) {
        /* Lines may have Windows line ends on any platform. */
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (!line.empty())
            paths.push_back(line);
    }
    if (paths.empty())
        G_fatal_error(_("No file names found in file '%s'"), list_file);
    return paths;
}

int main(int argc, char *argv[])
{
    G_gisinit(argv[0]);

    struct GModule *module = G_define_module();
    G_add_keyword(_("miscellaneous"));
    G_add_keyword(_("metadata"));
    G_add_keyword(_("extent"));
    G_add_keyword(_("point cloud"));
    G_add_keyword(_("LIDAR"));
    module->label = _("Prints metadata of point cloud files.");
    module->description =
        _("Reports extent, CRS, number of points, and dimensions of files in "
          "LAS, LAZ, COPC, and other formats supported by PDAL.");

    struct Option *input_opt = G_define_standard_option(G_OPT_F_BIN_INPUT);
    input_opt->required = NO;
    input_opt->multiple = YES;
    input_opt->label = _("Names of input point cloud files");
    input_opt->description =
        _("Files in LAS, LAZ, COPC, or another format supported by PDAL");
    input_opt->guisection = _("Input");

    struct Option *file_list_opt = G_define_standard_option(G_OPT_F_INPUT);
    file_list_opt->key = "file";
    file_list_opt->required = NO;
    file_list_opt->label = _("File containing names of input files");
    file_list_opt->description = _("One name of a point cloud file per line");
    file_list_opt->guisection = _("Input");

    struct Option *format_opt = G_define_standard_option(G_OPT_F_FORMAT);
    format_opt->options = "plain,shell,json";
    format_opt->descriptions =
        _("plain;Plain text output;"
          "shell;Shell script style output with number of points and extent "
          "in the CRS of the project;"
          "json;JSON (JavaScript Object Notation);");
    format_opt->guisection = _("Print");

    struct Flag *scan_flag = G_define_flag();
    scan_flag->key = 's';
    scan_flag->label =
        _("Read all points to get the number of points and extent");
    scan_flag->description =
        _("By default, values from the file header are used if available");

    G_option_required(input_opt, file_list_opt, NULL);
    G_option_exclusive(input_opt, file_list_opt, NULL);

    if (G_parser(argc, argv))
        return EXIT_FAILURE;

    std::vector<std::string> paths;
    if (file_list_opt->answer) {
        paths = read_file_list(file_list_opt->answer);
    }
    else {
        for (int i = 0; input_opt->answers[i]; i++)
            paths.push_back(input_opt->answers[i]);
    }

    /* Check all files first because reading may take a long time. */
    for (const std::string &path : paths) {
        /* PDAL can read some formats from URLs. */
        bool is_url = path.find("://") != std::string::npos;
        if (!is_url && !std::ifstream(path))
            G_fatal_error(_("Unable to open file '%s'"), path.c_str());
    }

    std::vector<FileInfo> files;
    for (const std::string &path : paths)
        files.push_back(get_file_info(path, scan_flag->answer));
    Summary summary = summarize(files);

    if (strcmp(format_opt->answer, "json") == 0)
        print_json(files, summary);
    else if (strcmp(format_opt->answer, "shell") == 0)
        print_shell(files, summary);
    else
        print_plain(files, summary);

    return EXIT_SUCCESS;
}
