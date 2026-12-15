#ifndef GEOMETRY_H
#define GEOMETRY_H

#include <cmath>

#ifdef __CUDACC__
#define GEOMETRY_FUNCTION __host__ __device__
#else
#define GEOMETRY_FUNCTION
#endif

namespace geometry {

GEOMETRY_FUNCTION inline double phi(double x, double y)
{
    return ::sin(x + y);
}

GEOMETRY_FUNCTION inline double width(double x)
{
    return x <= 1.0 ? 0.0 : 0.5 * ::sqrt(x * x - 1.0);
}

GEOMETRY_FUNCTION inline double integral_width(double x)
{
    if (x <= 1.0) return 0.0;
    const double s = ::sqrt(x * x - 1.0);
    return 0.25 * (x * s - ::log(x + s));
}

GEOMETRY_FUNCTION inline double cell_area(double xa, double xb, double ya, double yb)
{
    const double a = ::fmax(xa, 1.0), b = ::fmin(xb, 3.0);
    if (a >= b || ya >= yb) return 0.0;

    double xs[4] = {a};
    int n = 1;
    const double bounds[2] = {ya, yb};
    for (int k = 0; k < 2; ++k) {
        const double x = ::sqrt(1.0 + 4.0 * bounds[k] * bounds[k]);
        if (x > a && x < b) xs[n++] = x;
    }
    xs[n++] = b;
    for (int k = 1; k < n; ++k) {
        for (int j = k; j > 0 && xs[j - 1] > xs[j]; --j) {
            const double x = xs[j];
            xs[j] = xs[j - 1];
            xs[j - 1] = x;
        }
    }

    double area = 0.0;
    for (int k = 0; k + 1 < n; ++k) {
        const double lo = xs[k], hi = xs[k + 1];
        if (hi <= lo) continue;
        const double mid_width = width(0.5 * (lo + hi));
        if (::fmin(mid_width, yb) <= ::fmax(-mid_width, ya)) continue;
        const double iw = integral_width(hi) - integral_width(lo);
        const double dx = hi - lo;
        area += (mid_width < yb ? iw : yb * dx) - (-mid_width > ya ? -iw : ya * dx);
    }
    return area;
}

}

#undef GEOMETRY_FUNCTION

#endif
