#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

#include <grass/raster.h>

#include "raster3d_intern.h"

/*---------------------------------------------------------------------------*/

int Rast3d_is_xdr_null_num(const void *num, int isFloat)
{
    static const char null_bytes[8] = {(char)0xFF, (char)0xFF, (char)0xFF,
                                       (char)0xFF, (char)0xFF, (char)0xFF,
                                       (char)0xFF, (char)0xFF};

    return memcmp(num, null_bytes, isFloat ? 4 : 8) == 0;
}

/*---------------------------------------------------------------------------*/

int Rast3d_is_xdr_null_float(const float *f)
{
    return Rast3d_is_xdr_null_num(f, 1);
}

/*---------------------------------------------------------------------------*/

int Rast3d_is_xdr_null_double(const double *d)
{
    return Rast3d_is_xdr_null_num(d, 0);
}

/*---------------------------------------------------------------------------*/

void Rast3d_set_xdr_null_num(void *num, int isFloat)
{
    static const char null_bytes[8] = {(char)0xFF, (char)0xFF, (char)0xFF,
                                       (char)0xFF, (char)0xFF, (char)0xFF,
                                       (char)0xFF, (char)0xFF};

    memcpy(num, null_bytes, isFloat ? 4 : 8);
}

/*---------------------------------------------------------------------------*/

void Rast3d_set_xdr_null_double(double *d)
{
    Rast3d_set_xdr_null_num(d, 0);
}

/*---------------------------------------------------------------------------*/

void Rast3d_set_xdr_null_float(float *f)
{
    Rast3d_set_xdr_null_num(f, 1);
}

/*---------------------------------------------------------------------------*/

/*!
 * \brief Allocate the buffer of the map for a tile in the file
 *
 * This is called once when the map is opened. Rast3d_close() frees the buffer.
 *
 * \param map map which is being opened
 * \param misuseBytes number of additional bytes, so that the buffer can be
 *        used for other purposes, too
 * \return 1 on success, 0 on failure
 */
int Rast3d_init_fp_xdr(RASTER3D_Map *map, int misuseBytes)
{
    map->xdrLength = map->tileSize * RASTER3D_MAX(map->numLengthExtern,
                                                  map->numLengthIntern) +
                     misuseBytes;
    map->xdr = Rast3d_malloc(map->xdrLength);
    if (map->xdr == NULL) {
        Rast3d_error("Rast3d_init_fp_xdr: error in Rast3d_malloc");
        return 0;
    }

    return 1;
}

/*---------------------------------------------------------------------------*/

int Rast3d_init_copy_to_xdr(RASTER3D_Map *map, int sType)
{
    map->xdrOffset = 0;
    map->xdrTileType = sType;

    return 1;
}

/*---------------------------------------------------------------------------*/

static int xdr_put(RASTER3D_Map *map, const void *src)
{
    if (map->type == FCELL_TYPE) {
        if (map->xdrOffset + RASTER3D_XDR_FLOAT_LENGTH > (size_t)map->xdrLength)
            return 0;
        G_xdr_put_float((char *)map->xdr + map->xdrOffset, src);
        map->xdrOffset += RASTER3D_XDR_FLOAT_LENGTH;
    }
    else {
        if (map->xdrOffset + RASTER3D_XDR_DOUBLE_LENGTH >
            (size_t)map->xdrLength)
            return 0;
        G_xdr_put_double((char *)map->xdr + map->xdrOffset, src);
        map->xdrOffset += RASTER3D_XDR_DOUBLE_LENGTH;
    }
    return 1;
}

/*---------------------------------------------------------------------------*/

/*!
 * \brief Append values to the buffer of the map for a tile in the file
 *
 * Rast3d_init_copy_to_xdr() sets the type of the values and starts at the
 * beginning of the buffer.
 *
 * \param map open map which owns the buffer
 * \param src values to append
 * \param nofNum number of values
 * \return 1 on success, 0 on failure
 */
int Rast3d_copy_to_xdr(RASTER3D_Map *map, const void *src, int nofNum)
{
    int i;
    int type = map->type;
    int srcType = map->xdrTileType;
    int isFloat = (type == FCELL_TYPE);
    int externLength = map->numLengthExtern;
    int eltLength = Rast3d_length(srcType);
    void *xdrTmp = (char *)map->xdr + map->xdrOffset;
    double tmpValue, *tmp = &tmpValue;

    if (map->useXdr == RASTER3D_NO_XDR) {
        Rast3d_copy_values(src, 0, srcType, xdrTmp, 0, type, nofNum);
        map->xdrOffset += (size_t)nofNum * externLength;
        return 1;
    }

    for (i = 0; i < nofNum; i++, src = G_incr_void_ptr(src, eltLength)) {

        if (Rast3d_is_null_value_num(src, srcType)) {
            Rast3d_set_xdr_null_num(xdrTmp, isFloat);
            map->xdrOffset += externLength;
        }
        else {
            if (type == srcType) {
                if (!xdr_put(map, src)) {
                    Rast3d_error("Rast3d_copy_to_xdr: writing xdr failed");
                    return 0;
                }
            }
            else {
                if (type == FCELL_TYPE)
                    *((float *)tmp) = (float)*((double *)src);
                else
                    *((double *)tmp) = (double)*((float *)src);
                if (!xdr_put(map, tmp)) {
                    Rast3d_error("Rast3d_copy_to_xdr: writing xdr failed");
                    return 0;
                }
            }
        }

        xdrTmp = G_incr_void_ptr(xdrTmp, externLength);
    }

    return 1;
}

/*---------------------------------------------------------------------------*/

int Rast3d_init_copy_from_xdr(RASTER3D_Map *map, int dType)
{
    map->xdrOffset = 0;
    map->xdrTileType = dType;

    return 1;
}

/*---------------------------------------------------------------------------*/

static int xdr_get(RASTER3D_Map *map, void *dst)
{
    if (map->type == FCELL_TYPE) {
        if (map->xdrOffset + RASTER3D_XDR_FLOAT_LENGTH > (size_t)map->xdrLength)
            return 0;
        G_xdr_get_float(dst, (char *)map->xdr + map->xdrOffset);
        map->xdrOffset += RASTER3D_XDR_FLOAT_LENGTH;
    }
    else {
        if (map->xdrOffset + RASTER3D_XDR_DOUBLE_LENGTH >
            (size_t)map->xdrLength)
            return 0;
        G_xdr_get_double(dst, (char *)map->xdr + map->xdrOffset);
        map->xdrOffset += RASTER3D_XDR_DOUBLE_LENGTH;
    }
    return 1;
}

/*---------------------------------------------------------------------------*/

/*!
 * \brief Copy the next values from the buffer of the map for a tile in the file
 *
 * Rast3d_init_copy_from_xdr() sets the type of the values in memory and starts
 * at the beginning of the buffer.
 *
 * \param map open map which owns the buffer
 * \param nofNum number of values
 * \param dst memory for the values
 * \return 1 on success, 0 on failure
 */
int Rast3d_copy_from_xdr(RASTER3D_Map *map, int nofNum, void *dst)
{
    int i;
    int type = map->type;
    int dstType = map->xdrTileType;
    int isFloat = (type == FCELL_TYPE);
    int externLength = map->numLengthExtern;
    int eltLength = Rast3d_length(dstType);
    void *xdrTmp = (char *)map->xdr + map->xdrOffset;
    double tmpValue, *tmp = &tmpValue;

    if (map->useXdr == RASTER3D_NO_XDR) {
        Rast3d_copy_values(xdrTmp, 0, type, dst, 0, dstType, nofNum);
        map->xdrOffset += (size_t)nofNum * externLength;
        return 1;
    }

    for (i = 0; i < nofNum; i++, dst = G_incr_void_ptr(dst, eltLength)) {

        if (Rast3d_is_xdr_null_num(xdrTmp, isFloat)) {
            Rast3d_set_null_value(dst, 1, dstType);
            map->xdrOffset += externLength;
        }
        else {
            if (type == dstType) {
                if (!xdr_get(map, dst)) {
                    Rast3d_error("Rast3d_copy_from_xdr: reading xdr failed");
                    return 0;
                }
            }
            else {
                if (!xdr_get(map, tmp)) {
                    Rast3d_error("Rast3d_copy_from_xdr: reading xdr failed");
                    return 0;
                }
                if (type == FCELL_TYPE)
                    *((double *)dst) = (double)*((float *)tmp);
                else
                    *((float *)dst) = (float)*((double *)tmp);
            }
        }

        xdrTmp = G_incr_void_ptr(xdrTmp, externLength);
    }

    return 1;
}
