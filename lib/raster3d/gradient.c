/*!
   \file gradient.c

   \brief Gradient computation

   SPDX-FileCopyrightText: 2014 GRASS Development Team
   SPDX-License-Identifier: GPL-2.0-or-later

   \author Anna Petrasova
 */

#include <stdbool.h>

#include <grass/raster.h>
#include <grass/raster3d.h>

/* Store the null value for a null cell and zero when a cell needed for the
   derivative is null. Return true when the derivative can be computed. */
static bool can_compute(double value, double other1, double other2,
                        double *result)
{
    if (Rast_is_d_null_value(&value)) {
        Rast_set_d_null_value(result, 1);
        return false;
    }
    if (Rast_is_d_null_value(&other1) || Rast_is_d_null_value(&other2)) {
        *result = 0;
        return false;
    }
    return true;
}

/* Compute the derivative along a line of n cells, stride is the distance of two
   neighboring cells in the arrays. */
static void line_gradient(const double *values, int n, size_t stride,
                          double step, double *result)
{
    const double *last = values + (n - 1) * stride;
    double *last_result = result + (n - 1) * stride;
    double val0, val1, val2;
    int i;

    /* The only cell has no neighbors to compute the difference. */
    if (n == 1) {
        if (can_compute(values[0], 0, 0, result))
            *result = 0;
        return;
    }

    val0 = values[0];
    val1 = values[stride];

    /* The second order approximation needs three cells. */
    if (n == 2) {
        if (can_compute(val0, val1, 0, result))
            *result = (val1 - val0) / step;
        if (can_compute(val1, val0, 0, last_result))
            *last_result = (val1 - val0) / step;
        return;
    }

    val2 = values[2 * stride];
    if (can_compute(val0, val1, val2, result))
        *result = (-3 * val0 + 4 * val1 - val2) / (2 * step);

    for (i = 1; i < n - 1; i++) {
        val2 = values[(i + 1) * stride];
        if (can_compute(val1, val0, val2, &result[i * stride]))
            result[i * stride] = (val2 - val0) / (2 * step);
        val0 = val1;
        val1 = val2;
    }

    val0 = *(last - 2 * stride);
    val1 = *(last - stride);
    val2 = *last;
    if (can_compute(val2, val0, val1, last_result))
        *last_result = (3 * val2 - 4 * val1 + val0) / (2 * step);
}

/*!
   \brief Gradient computation

   Gradient computation (second order approximation)
   using central differencing scheme (plus forward and backward
   difference of second order approximation). When one or more of the cells,
   from which the gradient for a particular cell is computed, is null,
   gradient for that particular cell is set to 0.

   In a direction with only two cells, the gradient is their difference
   divided by the step. In a direction with only one cell, the gradient is 0
   unless the cell is null.

   The output arrays need to have the same size as the input array.

   \param array pointer to RASTER3D_Array with input values
   \param step array of x, y, z steps for gradient (resolution values)
   \param[out] grad_x pointer to RASTER3D_Array_double with gradient in x
   direction
   \param[out] grad_y pointer to RASTER3D_Array_double with gradient in y
   direction
   \param[out] grad_z pointer to RASTER3D_Array_double with gradient in z
   direction
 */
void Rast3d_gradient_double(RASTER3D_Array_double *array, double *step,
                            RASTER3D_Array_double *grad_x,
                            RASTER3D_Array_double *grad_y,
                            RASTER3D_Array_double *grad_z)
{
    int col, row, depth;
    const size_t row_stride = array->sx;
    const size_t depth_stride = row_stride * array->sy;

    for (depth = 0; depth < array->sz; depth++)
        for (row = 0; row < array->sy; row++)
            line_gradient(&RASTER3D_ARRAY_ACCESS(array, 0, row, depth),
                          array->sx, 1, step[0],
                          &RASTER3D_ARRAY_ACCESS(grad_x, 0, row, depth));

    /* Rows go from north to south, so the step is negative. */
    for (depth = 0; depth < array->sz; depth++)
        for (col = 0; col < array->sx; col++)
            line_gradient(&RASTER3D_ARRAY_ACCESS(array, col, 0, depth),
                          array->sy, row_stride, -step[1],
                          &RASTER3D_ARRAY_ACCESS(grad_y, col, 0, depth));

    for (row = 0; row < array->sy; row++)
        for (col = 0; col < array->sx; col++)
            line_gradient(&RASTER3D_ARRAY_ACCESS(array, col, row, 0), array->sz,
                          depth_stride, step[2],
                          &RASTER3D_ARRAY_ACCESS(grad_z, col, row, 0));
}
