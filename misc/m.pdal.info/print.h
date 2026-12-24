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

#ifndef M_PDAL_INFO_PRINT_H
#define M_PDAL_INFO_PRINT_H

#include <vector>

#include "info.h"

void print_plain(const std::vector<FileInfo> &files, const Summary &summary);
void print_shell(const std::vector<FileInfo> &files, const Summary &summary);
void print_json(const std::vector<FileInfo> &files, const Summary &summary);

#endif
