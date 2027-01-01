#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <grass/raster.h>

#include "raster3d_intern.h"

/* More threads gain little, and they take longer when other processes use the
 * cores. */
#define MAX_ENCODING_THREADS  8

/* On a busy computer, threads for a smaller map take longer than one thread. */
#define MIN_CELLS_FOR_THREADS (1 << 18)

/* Size in memory of the tiles which threads encode before one thread writes
 * them, at least one tile for each thread. The buffers need up to four times as
 * much. With less, threads wait for each other more often. */
#define ENCODING_BATCH_BYTES  (2 * 1024 * 1024)

/*---------------------------------------------------------------------------*/

static int cacheRead_readFun(int tileIndex, void *tileBuf, void *closure)
{
    RASTER3D_Map *map = closure;

    if (!Rast3d_read_tile(map, tileIndex, tileBuf, map->typeIntern)) {
        Rast3d_error("cacheRead_readFun: error in Rast3d_read_tile");
        return 0;
    }
    return 1;
}

/*---------------------------------------------------------------------------*/

static int initCacheRead(RASTER3D_Map *map, int nCached)
{
    map->cache =
        Rast3d_cache_new_read(nCached, map->tileSize * map->numLengthIntern,
                              map->nTiles, cacheRead_readFun, map);
    if (map->cache == NULL) {
        Rast3d_error("initCacheRead: error in Rast3d_cache_new_read");
        return 0;
    }

    return 1;
}

/*---------------------------------------------------------------------------*/

/*
   the map->index array is (ab)used to store the positions of the tiles in the
   file-cash. we can do this since we maintain the invariant for every tile
   that it is either in no file (index == -1) or in either the output-file
   (index >= 0) or the cash-file (index <= -2). to convert the file-position in
   the cash-file into an index we use the following function:

   index = - (fileposition + 2)

   symmetrically, we use

   fileposition = - (index + 2)

   to convert from index to the fileposition.
 */

/*---------------------------------------------------------------------------*/

/* Read the tile at the given position in the file-cache. */
static int readCacheFile(RASTER3D_Map *map, long pos, void *tileBuf)
{
    size_t nBytes = (size_t)map->tileSize * map->numLengthIntern;
    size_t offs = pos * (nBytes + sizeof(int));
    ssize_t res;

    if (lseek(map->cacheFD, offs, SEEK_SET) == -1) {
        Rast3d_error("readCacheFile: can't position file");
        return 0;
    }
    if ((res = read(map->cacheFD, tileBuf, nBytes)) < 0 ||
        (size_t)res != nBytes) {
        Rast3d_error("readCacheFile: can't read file");
        return 0;
    }
    return 1;
}

/*---------------------------------------------------------------------------*/

static int cacheWrite_readFun(int tileIndex, void *tileBuf, void *closure)
{
    RASTER3D_Map *map = closure;
    int index;
    size_t nBytes;
    size_t offs, offsLast;
    ssize_t res;
    long int pos;

    pos = map->index[tileIndex];

    /* tile has already been flushed onto output file or does not exist yet */
    if (pos >=
        -1) { /* note, Rast3d_read_tile takes care of the case pos == -1 */
        Rast3d_read_tile(map, tileIndex, tileBuf, map->typeIntern);
        return 1;
    }

    /* tile is in cache file */

    pos = -pos - 2; /* pos is shifted by 2 to avoid 0 and -1 */

    nBytes = (size_t)map->tileSize * map->numLengthIntern;
    offs = pos * (nBytes + sizeof(int));

    if (!readCacheFile(map, pos, tileBuf)) {
        Rast3d_error("cacheWrite_readFun: error in readCacheFile");
        return 0;
    }

    /* remove it from index */

    map->index[tileIndex] = -1;

    /* if it is the last tile in the file we are done */
    /* map->cachePosLast tells us the position of the last tile in the file */

    if (map->cachePosLast == pos) {
        map->cachePosLast--;
        return 1;
    }

    /* otherwise we move the last tile in the file into the position of */
    /* the tile we just read and update the hash information */

    offsLast = map->cachePosLast * (nBytes + sizeof(int));

    if (lseek(map->cacheFD, offsLast, SEEK_SET) == -1) {
        Rast3d_error("cacheWrite_readFun: can't position file");
        return 0;
    }
    if ((res = read(map->cacheFD, map->xdr, nBytes + sizeof(int))) < 0 ||
        (size_t)res != nBytes + sizeof(int)) {
        Rast3d_error("cacheWrite_readFun: can't read file");
        return 0;
    }

    if (lseek(map->cacheFD, offs, SEEK_SET) == -1) {
        Rast3d_error("cacheWrite_readFun: can't position file");
        return 0;
    }
    if ((res = write(map->cacheFD, map->xdr, nBytes + sizeof(int))) < 0 ||
        (size_t)res != nBytes + sizeof(int)) {
        Rast3d_error("cacheWrite_readFun: can't write file");
        return 0;
    }

    index = *((int *)((unsigned char *)map->xdr + nBytes));
    map->index[index] = -pos - 2;

    map->cachePosLast--;

    return 1;
}

/*---------------------------------------------------------------------------*/

static int cacheWrite_writeFun(int tileIndex, const void *tileBuf,
                               void *closure)
{
    RASTER3D_Map *map = closure;
    size_t nBytes;
    size_t offs;
    ssize_t res;

    if (map->index[tileIndex] != -1)
        return 1;

    map->cachePosLast++;
    nBytes = (size_t)map->tileSize * map->numLengthIntern;
    offs = map->cachePosLast * (nBytes + sizeof(int));

    if (lseek(map->cacheFD, offs, SEEK_SET) == -1) {
        Rast3d_error("cacheWrite_writeFun: can't position file");
        return 0;
    }
    if ((res = write(map->cacheFD, tileBuf, nBytes)) < 0 ||
        (size_t)res != nBytes) {
        Rast3d_error("cacheWrite_writeFun: can't write file");
        return 0;
    }
    if (write(map->cacheFD, &tileIndex, sizeof(int)) != sizeof(int)) {
        Rast3d_error("cacheWrite_writeFun: can't write file");
        return 0;
    }

    map->index[tileIndex] = -map->cachePosLast - 2;

    return 1;
}

/*---------------------------------------------------------------------------*/

static int disposeCacheWrite(RASTER3D_Map *map)
{
    if (map->cacheFD >= 0) {
        if (close(map->cacheFD) != 0) {
            Rast3d_error("disposeCacheWrite: could not close file");
            return 0;
        }
        remove(map->cacheFileName);
        Rast3d_free(map->cacheFileName);
    }

    Rast3d_cache_dispose(map->cache);

    return 1;
}

/*---------------------------------------------------------------------------*/

static int initCacheWrite(RASTER3D_Map *map, int nCached)
{
    map->cacheFileName = G_tempfile();
    map->cacheFD = open(map->cacheFileName, O_RDWR | O_CREAT | O_TRUNC, 0666);

    if (map->cacheFD < 0) {
        Rast3d_error("initCacheWrite: could not open file");
        return 0;
    }

    map->cachePosLast = -1;

    map->cache = Rast3d_cache_new(nCached, map->tileSize * map->numLengthIntern,
                                  map->nTiles, cacheWrite_writeFun, map,
                                  cacheWrite_readFun, map);

    if (map->cache == NULL) {
        disposeCacheWrite(map);
        Rast3d_error("initCacheWrite: error in Rast3d_cache_new");
        return 0;
    }

    return 1;
}

/*---------------------------------------------------------------------------*/

int Rast3d_init_cache(RASTER3D_Map *map, int nCached)
{
    if (map->operation == RASTER3D_READ_DATA) {
        if (!initCacheRead(map, nCached)) {
            Rast3d_error("Rast3d_init_cache: error in initCacheRead");
            return 0;
        }
        return 1;
    }

    if (!initCacheWrite(map, nCached)) {
        Rast3d_error("Rast3d_init_cache: error in initCacheWrite");
        return 0;
    }

    return 1;
}

/*---------------------------------------------------------------------------*/

static int disposeCacheRead(RASTER3D_Map *map)
{
    Rast3d_cache_dispose(map->cache);
    return 1;
}

/*---------------------------------------------------------------------------*/

int Rast3d_dispose_cache(RASTER3D_Map *map)
{
    if (map->operation == RASTER3D_READ_DATA) {
        if (!disposeCacheRead(map)) {
            Rast3d_error("Rast3d_dispose_cache: error in disposeCacheRead");
            return 0;
        }
        return 1;
    }

    if (!disposeCacheWrite(map)) {
        Rast3d_error("Rast3d_dispose_cache: error in disposeCacheWrite");
        return 0;
    }

    return 1;
}

/*---------------------------------------------------------------------------*/

/* One tile while it is encoded and written. Each tile has its own buffers, so
 * different threads can encode different tiles. */
struct encodedTile {
    /* Copy of the open map with its own range, xdr, and tmpCompress. The rest
     * is shared, so the copy is only for Rast3d__encode_tile(). */
    RASTER3D_Map map;
    int tileIndex;
    /* Cells of the tile in the cache or in tileBuf */
    const void *tile;
    void *tileBuf;
    unsigned char *encoded;
    int nBytes;
};

/*---------------------------------------------------------------------------*/

static void freeEncodedTiles(struct encodedTile *tiles, int nTiles)
{
    int i;

    for (i = 0; tiles != NULL && i < nTiles; i++) {
        Rast3d_free(tiles[i].map.xdr);
        Rast3d_free(tiles[i].map.tmpCompress);
        Rast3d_free(tiles[i].tileBuf);
        Rast3d_free(tiles[i].encoded);
    }
    Rast3d_free(tiles);
}

/*---------------------------------------------------------------------------*/

static struct encodedTile *newEncodedTiles(RASTER3D_Map *map, int nTiles)
{
    int i;
    int status = 1;
    struct encodedTile *tiles = Rast3d_malloc(nTiles * sizeof(*tiles));

    for (i = 0; tiles != NULL && i < nTiles; i++) {
        tiles[i].map = *map;
        status &= Rast3d__init_buffers(&tiles[i].map);
        tiles[i].tileBuf = Rast3d_malloc(map->tileSize * map->numLengthIntern);
        tiles[i].encoded = Rast3d_malloc(Rast3d__encoded_tile_bound(map));
        status &= tiles[i].tileBuf != NULL && tiles[i].encoded != NULL;
    }
    if (!status) {
        freeEncodedTiles(tiles, nTiles);
        return NULL;
    }
    return tiles;
}

/*---------------------------------------------------------------------------*/

/* Get the number of threads for encoding the tiles of a map. This is the number
 * which OpenMP would use, so it follows the nprocs option of the tool when the
 * tool has one. */
static int getEncodingThreads(const RASTER3D_Map *map G_UNUSED)
{
#if defined(_OPENMP)
    double nCells =
        (double)map->region.cols * map->region.rows * map->region.depths;

    /* A tool can write several maps, each in one of its own threads. */
    if (!omp_in_parallel() && nCells >= MIN_CELLS_FOR_THREADS)
        return RASTER3D_MIN(omp_get_max_threads(), MAX_ENCODING_THREADS);
#endif
    return 1;
}

/*---------------------------------------------------------------------------*/

/* Write all tiles which are not in the output file yet in the order of their
 * index, so that the file does not depend on the size of the cache or on the
 * number of threads. Threads encode several tiles, and then one thread writes
 * them. Neither the cache nor the file-cache changes. */
static int writeAllTiles(RASTER3D_Map *map)
{
    RASTER3D_cache *cache = map->cache;
    int nThreads = getEncodingThreads(map);
    int maxTiles = 1;
    struct encodedTile *tiles;
    int status;
    int tileIndex = 0;

    if (nThreads > 1) {
        maxTiles =
            ENCODING_BATCH_BYTES / (map->tileSize * map->numLengthIntern);
        maxTiles = RASTER3D_MAX(maxTiles, nThreads);
        maxTiles = RASTER3D_MIN(maxTiles, map->nTiles);
    }
    tiles = newEncodedTiles(map, maxTiles);
    status = tiles != NULL;

    while (status && tileIndex < map->nTiles) {
        int i;
        int nTiles = 0;

        for (; status && tileIndex < map->nTiles && nTiles < maxTiles;
             tileIndex++) {
            struct encodedTile *t = &tiles[nTiles];
            long pos = map->index[tileIndex];

            if (pos <= -2) {
                status = readCacheFile(map, -pos - 2, t->tileBuf);
                t->tile = t->tileBuf;
            }
            else {
                int elt = Rast3d_cache_hash_name2index(cache->hash, tileIndex);

                /* The tile is already in the output file, or it has only
                 * nulls, because no cell was written. */
                if (pos >= 0 || elt == -1)
                    continue;
                t->tile = cache->elts + (size_t)cache->eltSize * elt;
            }
            t->tileIndex = tileIndex;
            nTiles++;
        }

        if (!status || nTiles == 0)
            break;

#pragma omp parallel for num_threads(RASTER3D_MIN(nThreads, nTiles)) \
    schedule(dynamic)
        for (i = 0; i < nTiles; i++) {
            struct encodedTile *t = &tiles[i];

            Rast3d_range_init(&t->map);
            t->nBytes = Rast3d__encode_tile(&t->map, t->tileIndex, t->tile,
                                            map->typeIntern, t->encoded);
        }

        for (i = 0; status && i < nTiles; i++) {
            struct encodedTile *t = &tiles[i];

            status = t->nBytes > 0 &&
                     Rast3d__write_encoded_tile(map, t->tileIndex, t->encoded,
                                                t->nBytes);
            /* This ignores the null values in the range of a tile with only
             * nulls. */
            Rast_update_fp_range(t->map.range.min, &map->range);
            Rast_update_fp_range(t->map.range.max, &map->range);
        }
    }

    freeEncodedTiles(tiles, maxTiles);

    return status;
}

/*---------------------------------------------------------------------------*/

int Rast3d_flush_all_tiles(RASTER3D_Map *map)
{
    if (map->operation == RASTER3D_WRITE_DATA) {
        if (!writeAllTiles(map)) {
            Rast3d_error("Rast3d_flush_all_tiles: error in writeAllTiles");
            return 0;
        }
        /* The file-cache is empty now. */
        map->cachePosLast = -1;
    }

    /* This also fails when a tile was lost because it could not be written to
     * the file-cache. Many tools do not check that when they write a cell. */
    if (!Rast3d_cache_remove_all(map->cache)) {
        Rast3d_error(
            "Rast3d_flush_all_tiles: error in Rast3d_cache_remove_all");
        return 0;
    }

    return 1;
}
