#include "geometry.h"

#include <algorithm>
#include <cmath>

namespace {

const double XL = 1.0, XR = 3.0;

double g(double x) { return x <= 1.0 ? 0.0 : 0.5 * std::sqrt(x * x - 1.0); }

double G(double x)
{
    if (x <= 1.0) return 0.0;
    double s = std::sqrt(x * x - 1.0);
    return 0.25 * (x * s - std::log(x + s));
}

double g_inv(double c) { return std::sqrt(1.0 + 4.0 * c * c); }

}

bool in_domain(double x, double y) { return x > XL && x < XR && x * x - 4.0 * y * y > 1.0; }

double phi(double x, double y) { return std::sin(x + y); }

double cell_area(double xa, double xb, double ya, double yb)
{
    double a = std::max(xa, XL), b = std::min(xb, XR);
    if (a >= b || ya >= yb) return 0.0;

    double pts[4];
    int n = 0;
    pts[n++] = a;
    double cs[2] = {std::fabs(ya), std::fabs(yb)};
    for (int k = 0; k < 2; ++k) {
        double xc = g_inv(cs[k]);
        if (xc > a && xc < b) pts[n++] = xc;
    }
    pts[n++] = b;
    for (int k = 1; k < n; ++k)
        for (int m = k; m > 0 && pts[m - 1] > pts[m]; --m) std::swap(pts[m - 1], pts[m]);

    double s = 0.0;
    for (int k = 0; k + 1 < n; ++k) {
        double lo = pts[k], hi = pts[k + 1];
        if (hi <= lo) continue;
        double gm = g(0.5 * (lo + hi));
        bool up_g = gm < yb;
        bool low_g = -gm > ya;
        double upper = up_g ? gm : yb, lower = low_g ? -gm : ya;
        if (upper <= lower) continue;
        double Ig = G(hi) - G(lo), L = hi - lo;
        s += (up_g ? Ig : yb * L) - (low_g ? -Ig : ya * L);
    }
    return s;
}
