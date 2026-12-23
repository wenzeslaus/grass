## DESCRIPTION

*v.out.pdal* exports points from a 3D vector map to a point cloud file with
the [PDAL](https://pdal.io/) library. The format of the file is determined by
the extension of the **output** file name:

- `.las` for LAS,
- `.laz` for compressed LAS (LAZ),
- `.copc.laz` for Cloud Optimized Point Cloud (COPC).

By default, all points are exported with their coordinates only. Return
information, class, and RGB color can be exported in addition, either from
categories or from attributes.

The **return_layer**, **class_layer**, and **rgb_layer** options export values
stored as categories. They read the categories the way *[v.in.pdal](v.in.pdal.md)*
writes them with its options of the same names.

The options with names ending with **_column** export values from the attribute
table connected to the layer given by the **layer** option, which needs to be
set to a specific layer. The **rgb_column** option takes colors in the `R:G:B`
form, while **red_column**, **green_column**, and **blue_column** take
individual numbers.

If the vector map has a color table (see *[v.colors](v.colors.md)*) and the
**layer** option is set to a specific layer, the colors of the categories in
that layer are exported unless other colors are requested or the **-w** flag is
used. Points with categories without a color are exported as black.

The **-r** flag limits the export to the 2D extent of the current computational
region (see *[g.region](g.region.md)*). The **cats** and **where** options limit
the export by categories and attributes in the given **layer**. When **layer** is
set to a specific layer, points without a category in that layer are not
exported. When no points are selected, a file without points is created (for COPC,
the export ends with an error).

## NOTES

### Coordinates

The LAS format, including LAZ and COPC, stores coordinates as integers which are
multiples of a scale. The scale is set by the **las_xyscale** and **las_zscale**
options. For example, the scale 0.01 preserves two decimal places, while the
scale 1 preserves none. For data in degrees, use a much finer scale than the
default one, for example, 0.0000001. The coordinates are stored relative to an
offset, which is the first exported point rounded down to whole map units.
Points too far from it for the given scale, i.e., more than about 2 billion
times the scale, cause an error.

The coordinate reference system (CRS) of the current project is written to the
file. Files exported from a project without a CRS (XY project) do not have any.

### Attributes

The files use LAS version 1.4 with point format 7 when colors are exported and
point format 6 otherwise. This allows for classes from 0 to 255 and for up to
15 returns. Every exported point needs to have all the requested values, the
values need to be in the valid range, and the return number cannot be greater
than the number of returns. Otherwise, the export ends with an error and the
incomplete output file is removed.

Categories in **return_layer** distinguish only first, mid, and last returns.
They are exported as return 1 of 1, 2 of 3, and 3 of 3, respectively. Use
**return_column** together with **n_returns_column** to export actual numbers.
When no return information is requested, each point is exported as return 1 of 1.

Color values are exported as they are. The LAS specification expects colors
in the range from 0 to 65535, but colors in GRASS are in the range from 0 to 255
and many files use that range, too.

### COPC

COPC files can be created only with PDAL version 2.4 or newer.

### Memory

Points are exported to LAS and LAZ one after another, so the size of the vector
map is not limited by the available memory. However, attribute columns are
loaded to memory. For COPC, PDAL needs to have all points in memory.

### Differences from v.out.lidar

*v.out.pdal* does not need the libLAS library, which *v.out.lidar* uses. The
names of the options are the same except for **id_layer**, which has no effect in
*v.out.lidar* and does not exist here. Furthermore, *v.out.pdal*:

- requires a 3D vector map,
- applies **where** even when no columns are exported,
- requires **layer** to be set to a specific layer when **cats** is used,
- requires **return_column** and **n_returns_column** to be used together,
  and the same for **red_column**, **green_column**, and **blue_column**,
- does not allow for more than one source of the same information,
- ends with an error when a point does not have a category in **return_layer**,
  **class_layer**, or **rgb_layer** instead of leaving out the point.

## EXAMPLES

Export a digital elevation model as points in the compressed LAS format:

```sh
g.region raster=elevation res=100
r.to.vect input=elevation output=elevation_points type=point -z
v.out.pdal input=elevation_points output=elevation_points.laz
```

Import first returns with their classes and export only the ground points to
a new file:

```sh
v.in.pdal input=points.laz output=points return_filter=first \
    id_layer=1 class_layer=2
v.out.pdal input=points layer=2 cats=2 class_layer=2 output=ground.laz
```

Export points with class and color from an attribute table, keeping millimeters:

```sh
v.out.pdal input=points layer=1 class_column=class rgb_column=GRASSRGB \
    output=points.copc.laz las_xyscale=0.001 las_zscale=0.001
```

## REFERENCES

- [ASPRS LAS format](https://github.com/ASPRSorg/LAS)
- [COPC specification](https://copc.io/)
- [PDAL library](https://pdal.io/)

## SEE ALSO

*[r.in.pdal](r.in.pdal.md), [v.in.pdal](v.in.pdal.md),
[v.out.ascii](v.out.ascii.md), [v.out.lidar](v.out.lidar.md),
[v.out.ogr](v.out.ogr.md), [v.to.3d](v.to.3d.md)*

## AUTHORS

Vaclav Petras
