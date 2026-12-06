# Initialize the GIS library without checking for a mapset, so Python
# code can use the library with or without a session. Functions which
# open files in a mapset require the initialization. A later
# G_gisinit() call returns without doing anything.
G_no_gisinit()
