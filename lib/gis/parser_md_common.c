/*!
   \file lib/gis/parser_md_common.c

   \brief GIS Library - Argument parsing functions (Markdown output)

   SPDX-FileCopyrightText: 2023-2025 GRASS Development Team
   SPDX-License-Identifier: GPL-2.0-or-later

   \author Martin Landa
 */
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include <grass/gis.h>
#include <grass/glocale.h>

#include "parser_local_proto.h"

/*!
 * \brief Start a new line within a list item
 *
 * The line break is visible in the rendered text.
 *
 * \param file File to print to
 * \param indent Indentation of the text of the list item
 */
void G__md_print_line_break(FILE *file, const char *indent)
{
    fprintf(file, MD_NEWLINE "\n%s", indent);
}

/*!
 * \brief Format text for Markdown output
 */
#define do_escape(c, escaped) \
    case c:                   \
        fputs(escaped, f);    \
        break

void G__md_print_escaped(FILE *f, const char *str, const char *indent)
{
    const char *s;
    bool has_text = false;
    bool line_break = false;

    for (s = str; *s; s++) {
        // A line without text would end a list item, so a line break is
        // printed only between two lines which have text.
        if (*s == '\n') {
            line_break = has_text;
            continue;
        }
        bool blank = *s == ' ' || *s == '\t';
        if (line_break) {
            // Spaces and tabs at the start of a line are only for a terminal.
            if (blank)
                continue;
            G__md_print_line_break(f, indent);
            line_break = false;
        }
        if (!blank)
            has_text = true;
        switch (*s) {
        case '\t':
            fputc(' ', f);
            break;
        case '<':
            fputs("&lt;", f);
            break;
        case '>':
            fputs("&gt;", f);
            break;
        case '*':
            fputs("\\*", f);
            break;
        default:
            fputc(*s, f);
        }
    }
}

/*!
 * \brief Print a label or a description on a new line within a list item
 *
 * Nothing is printed when there is no text because an empty line would end
 * the list item.
 *
 * \param file File to print to
 * \param text Text to print or NULL
 * \param indent Indentation of the text of the list item
 */
void G__md_print_text(FILE *file, const char *text, const char *indent)
{
    if (!text || text[strspn(text, " \t\n")] == '\0')
        return;
    G__md_print_line_break(file, indent);
    G__md_print_escaped(file, text, indent);
}

void G__md_print_escaped_for_options(FILE *f, const char *str)
{
    const char *s;

    for (s = str; *s; s++) {
        switch (*s) {
            do_escape('\n', "\n\n");
            do_escape(',', ", ");
        default:
            fputc(*s, f);
        }
    }
}

#undef do_escape

// This can eventually go to a file with functions related to Option,
// but for now it is here until parser.c is refactored.
/**
 * \brief Get number of tuple items if option is a tuple
 *
 * Note that parser code generally does not consider tuples with only one
 * item, so this function never returns 1.
 *
 * The number of items is determined by counting commas in the option key
 * description.
 *
 * \param opt Option definition
 * \return Number of items or zero if not a tuple
 */
int G__option_num_tuple_items(const struct Option *opt)
{
    // If empty, it cannot be considered a tuple.
    if (!opt->key_desc)
        return 0;

    int n_items = 1;
    const char *ptr;

    for (ptr = opt->key_desc; *ptr != '\0'; ptr++)
        if (*ptr == ',')
            n_items++;

    // Only one item is not considered a tuple.
    if (n_items == 1)
        return 0;
    // Only two and more items are a tuple.
    return n_items;
}
