## DESCRIPTION

*m.pdal.info* prints metadata of point cloud files. It reports the number
of points, the extent including the vertical range, the coordinate
reference system (CRS), and the dimensions (attributes of points) which
are present. For LAS-based formats (LAS, LAZ, and COPC), it also reports
selected fields of the file header.

The files can be in any format which can be read by the
[PDAL](https://pdal.io/) library and which PDAL recognizes from the file
name. No data is imported and the current computational region is not
changed.

One or more files are provided using the **input** option. Alternatively,
the **file** option takes a text file with one file name per line, which
is the same type of file *[r.in.pdal](r.in.pdal.md)* uses.

The **format** option determines the output:

- `plain` is text for reading.
- `shell` is a set of `key=value` pairs with a summary of all files.
- `json` contains all the information for each file and the summary.

## NOTES

### Header and scan

The number of points and the extent are taken from the file header, so
the time needed does not depend on the size of the file. All points are
read only when the values are not in the header, which is the case for
text files, or when the **-s** flag is used. The flag is useful when the
header is not correct, for example, after the file was modified by
software which did not update the header. All other values always come
from the header.

The points are read in small parts, so memory use does not depend on
the size of the file. Exceptions are formats which PDAL can read only as
a whole file into memory.

### Extent and CRS

For each file, the extent is reported in the CRS of the file and in the
CRS of the current project. The latter is what is needed to set the
computational region because *[r.in.pdal](r.in.pdal.md)* and
*[v.in.pdal](v.in.pdal.md)* reproject the points to the CRS of the
project. It is the extent of the reprojected original extent, so it is
typically slightly larger than the extent of the reprojected points.

The extent of all files together is reported only in the CRS of the
project because the files may differ in their CRS.

When the CRS of the file is missing or the project does not have any CRS,
the coordinates cannot be reprojected. In that case, a warning is printed
and the coordinates are used without a change, which corresponds to
importing the file with the **-o** flag.

The CRS of the file is considered matching the CRS of the project under
the same conditions as in *[r.in.pdal](r.in.pdal.md)*. The vertical part
of the CRS is not compared.

The extent is not available for files without any points and for files
without X and Y dimensions. When the Z dimension is missing, zero is used
for the vertical range. The extent of all files is not available when it
is missing for any file which contains points.

### Shell output

The keys are `files` (number of files), `points` (number of points in all
files), and `n`, `s`, `e`, `w`, `t`, and `b` with the extent of all files
in the CRS of the project. The names are the same as the names of
*[g.region](g.region.md)* options. All values are numbers.

When the extent is not available, `format=shell` ends with an error and
prints no values, while the other formats report the extent as not
available. In scripts, store the output in a variable before using *eval*
as in the example below, so that the error can be detected, for example,
with `set -e`. With `eval $(m.pdal.info ...)`, the shell ignores the error
and variables from an earlier use keep their values.

### JSON output

The JSON output is an object with these items:

- `points`: number of points in all files
- `project_extent`: extent of all files in the CRS of the project
- `files`: list of objects, one for each file

The object for a file contains:

- `file`: file name as provided
- `reader`: name of the PDAL reader
- `points`: number of points
- `scanned`: true if the tool read all points to get their number and
  extent, false if the values are as provided by PDAL for the file header
- `crs`: null if the CRS is missing, otherwise an object with `name`,
  `horizontal_code` (authority and code such as `EPSG:3358` or
  `ESRI:102719`, for a compound CRS, the code of its horizontal part,
  null if the CRS does not have a code), `wkt`, and `matches_project`
  (true or false)
- `extent`: extent in the CRS of the file
- `project_extent`: extent in the CRS of the project
- `reprojected`: true if `project_extent` was obtained by reprojection
- `dimensions`: list of names which can be used, for example, as
  **user_dimension** in *[r.in.pdal](r.in.pdal.md)*
- `las`: null for formats not based on LAS, otherwise an object with
  `version`, `point_format`, `compressed`, `scale` and `offset` (objects
  with `x`, `y`, and `z`), `global_encoding`, `system_id`, `software_id`,
  `creation_year`, and `creation_day_of_year`

An extent is an object with `north`, `south`, `east`, `west`, `top`, and
`bottom`. All items are always present and values which are not available
are null.

## EXAMPLES

### Print metadata

Print information about a file which has a different CRS than the current
project:

```sh
m.pdal.info input=points.las
```

```text
File: points.las
PDAL reader: readers.las
Points: 10
CRS: NAD83(2011) / UTM zone 17N
Horizontal CRS code: EPSG:6346
CRS matches the project: no
Extent:
  North: 3958784.01
  South: 3958772.11
  East: 708740.42
  West: 708728.46
  Top: 109
  Bottom: 100
Extent in the CRS of the project:
  North: 222012.100570346
  South: 221999.961345155
  East: 637512.123477166
  West: 637499.92550565
  Top: 109
  Bottom: 100
Dimensions: X, Y, Z, Intensity, ReturnNumber, NumberOfReturns, ...
LAS version: 1.2
LAS point format: 3
Compressed: no
...
```

### Set computational region to the extent of a file

<!-- markdownlint-capture -->
<!-- markdownlint-disable MD046 -->

=== "Command line"

    ```sh
    info=$(m.pdal.info input=points.las format=shell)
    eval "$info"
    g.region n=$n s=$s e=$e w=$w res=1 -a
    r.in.pdal input=points.las output=elevation
    ```

=== "Python (grass.tools)"

    ```python
    from grass.tools import Tools

    tools = Tools()
    info = tools.m_pdal_info(input="points.las", format="json")
    extent = info["project_extent"]
    tools.g_region(
        n=extent["north"],
        s=extent["south"],
        e=extent["east"],
        w=extent["west"],
        res=1,
        flags="a",
    )
    tools.r_in_pdal(input="points.las", output="elevation")
    ```

<!-- markdownlint-restore -->

The output with `format=shell` used in the example is:

```text
files=1
points=10
n=222012.100570346
s=221999.961345155
e=637512.123477166
w=637499.92550565
t=109
b=100
```

### Find files with a different CRS

```python
from pathlib import Path

from grass.tools import Tools

tools = Tools()
info = tools.m_pdal_info(input=sorted(Path("tiles").glob("*.laz")), format="json")
for item in info["files"]:
    if not item["crs"]:
        print(item["file"], "has no CRS")
    elif not item["crs"]["matches_project"]:
        print(item["file"], item["crs"]["name"])
```

## SEE ALSO

*[g.region](g.region.md), [r.in.pdal](r.in.pdal.md),
[v.in.pdal](v.in.pdal.md)*

[PDAL - Point Data Abstraction Library](https://pdal.io/)

## AUTHORS

Vaclav Petras
