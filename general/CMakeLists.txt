build_program_in_subdir(g.access DEPENDS grass_gis)
build_program_in_subdir(g.copy DEPENDS grass_gis grass_manage)
build_program_in_subdir(g.dirseps DEPENDS grass_gis)
build_program_in_subdir(g.filename DEPENDS grass_gis)
build_program_in_subdir(g.findetc DEPENDS grass_gis)
build_program_in_subdir(g.findfile DEPENDS grass_gis grass_manage grass_parson)
build_program_in_subdir(g.gisenv DEPENDS grass_gis)
build_program_in_subdir(g.mapset DEPENDS grass_gis grass_parson)
build_program_in_subdir(g.mapsets DEPENDS grass_gis grass_parson)
build_program_in_subdir(g.message DEPENDS grass_gis)
build_program_in_subdir(
    g.mkfontcap
    DEPENDS grass_gis
    PRIMARY_DEPENDS Freetype::Freetype
)
add_dependencies(g.mkfontcap fonts)

set(fontcap_file ${OUTDIR}/${GRASS_INSTALL_ETCDIR}/fontcap)

add_custom_command(
    OUTPUT ${fontcap_file}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${OUTDIR}/${GRASS_INSTALL_ETCDIR}
    COMMAND ${grass_env_command} $<TARGET_FILE:g.mkfontcap> -s > ${fontcap_file}
    DEPENDS g.mkfontcap fonts
    VERBATIM
)

add_custom_target(generate_fontcap ALL DEPENDS ${fontcap_file})

# The fontcap file lists the stroke fonts in the build tree, with native
# directory separators. Install a copy which lists them in the fonts directory
# of the installation instead. The copy is made at install time so that it
# uses the prefix given to cmake --install, which may be relative to the
# current directory.
set(installed_fontcap_file ${CMAKE_CURRENT_BINARY_DIR}/fontcap)
install(
    CODE
        "file(TO_NATIVE_PATH [[${RUNTIME_GRASS_FONTSDIR}]] build_fontsdir)
        get_filename_component(fontsdir
            \"\${CMAKE_INSTALL_PREFIX}/${GRASS_INSTALL_FONTSDIR}\" ABSOLUTE)
        file(TO_NATIVE_PATH \"\${fontsdir}\" fontsdir)
        file(READ [[${fontcap_file}]] fontcap)
        string(REPLACE
            \"\${build_fontsdir}\" \"\${fontsdir}\" fontcap \"\${fontcap}\")
        file(WRITE [[${installed_fontcap_file}]] \"\${fontcap}\")"
)
install(FILES ${installed_fontcap_file} DESTINATION ${GRASS_INSTALL_ETCDIR})

build_program_in_subdir(g.parser DEPENDS grass_gis)
build_program_in_subdir(g.pnmcomp DEPENDS grass_gis)
build_program_in_subdir(g.ppmtopng DEPENDS grass_gis PRIMARY_DEPENDS PNG::PNG)
build_program_in_subdir(
    g.proj
    DEPENDS PROJ::proj grass_gis grass_gproj grass_parson
    OPTIONAL_DEPENDS GDAL::GDAL
)

build_program_in_subdir(
    g.region
    DEPENDS
        ${LIBM}
        PROJ::proj
        grass_gis
        grass_gmath
        grass_gproj
        grass_parson
        grass_raster
        grass_raster3d
        grass_vector
)

build_program_in_subdir(g.rename DEPENDS grass_gis grass_manage grass_raster)
build_program_in_subdir(g.tempfile DEPENDS grass_gis)

build_program_in_subdir(
    g.version
    DEPENDS grass_gis grass_parson
    OPTIONAL_DEPENDS GDAL::GDAL GEOS::geos_c PROJ::proj SQLite3::SQLite3
    DEFS
        "-DARCH=\"${BUILD_ARCH}\""
        "-DGRASS_VERSION_GIT=\"${GRASS_VERSION_GIT}\""
        "-DGRASS_VERSION_NUMBER=\"${GRASS_VERSION_NUMBER}\""
        "-DGRASS_VERSION_UPDATE_PKG=${GRASS_VERSION_UPDATE_PKG}"
)

if(WITH_CAIRO AND WITH_X11 AND CAIRO_HAS_XLIB_XRENDER_SURFACE)
    if(NOT MSVC)
        build_program_in_subdir(
            g.cairocomp
            DEPENDS Fontconfig::Fontconfig X11::X11 grass_gis
            PRIMARY_DEPENDS Cairo::Cairo
        )
    endif()
endif()

add_subdirectory(manage/lister)

build_program_in_subdir(
    g.list
    DEPENDS
        grass_gis
        grass_manage
        grass_parson
        grass_raster
        grass_raster3d
        grass_vector
)
add_dependencies(g.list cell vector)

build_program_in_subdir(g.remove DEPENDS grass_gis grass_manage grass_raster)

build_program_in_subdir(g.gui DEPENDS grass_raster grass_gis)
