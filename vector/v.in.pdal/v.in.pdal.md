## DESCRIPTION

Imports a point cloud (e.g. from a LAS file) as vector points with the
PDAL library. *v.in.pdal* supports the following filters:

- 2D region filter
- Z coordinates filter
- return filter
- class filter
- vector mask (areas in a vector map)

## NOTES

The coordinate reference system (CRS) of the input is read from the file
metadata and compared with the CRS of the current project (previously
called location). When the two differ, the points are reprojected to the
project's CRS during the import. The **-w** flag, which used to be
required to allow the reprojection, is deprecated and has no effect.

The **-o** flag skips the CRS check and assumes that the input is
already in the project's CRS. Use it when the file has no CRS metadata
or when the metadata is known to be wrong; without it, the import of a
file without CRS metadata fails.

The **mask** option limits the import to points inside the areas of a
vector map (the Z coordinate is not used). With the **-u** flag, only
points outside of the areas are imported. The flag inverts only the mask,
not the other filters. The mask is applied after the points are
reprojected to the project's CRS.

All areas with a centroid are used by default. With **mask_layer**, only
areas with a category in the given layer are used. An area without a
centroid, such as a hole in another area, is not part of the mask. Points
exactly on the outer boundary of an area are inside, and points exactly on
the boundary of a hole are outside. The vector map needs to have topology
(see *[v.build](v.build.md)*).

## EXAMPLES

Import only XYZ coordinates of points, limit the import to the
current computational region. The points are reprojected to the
project's CRS if the CRS of the input differs:

```sh
v.in.pdal input=points.las output=points -c -r
```

Import only points of class 2 (ground) which are outside of areas in the
vector map *buildings*:

```sh
v.in.pdal input=points.las output=ground class_filter=2 mask=buildings -u
```

## REFERENCES

- V. Petras, A. Petrasova, J. Jeziorska, H. Mitasova (2016): *Processing
  UAV and lidar point clouds in GRASS GIS*. XXIII ISPRS Congress 2016
  \[[ISPRS
  Archives](https://doi.org/10.5194/isprs-archives-XLI-B7-945-2016),
  [ResearchGate](https://www.researchgate.net/publication/304340172_Processing_UAV_and_lidar_point_clouds_in_GRASS_GIS)\]

## SEE ALSO

*[r.in.pdal](r.in.pdal.md), [g.region](g.region.md),
[v.vect.stats](v.vect.stats.md), [v.in.ogr](v.in.ogr.md)*

## AUTHOR

Vaclav Petras, [NCSU GeoForAll
Lab](https://geospatial.ncsu.edu/geoforall/)
