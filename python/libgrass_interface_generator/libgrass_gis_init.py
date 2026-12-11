# Initialize the GIS library on import without checking for a mapset, so
# Python code can use the library with or without a session. The
# initialization sets the byte order of portable output, the compression
# level, and, on Windows, the binary mode of files. Opening files in
# a mapset requires it. A later G_gisinit() call does nothing.
G_no_gisinit()
