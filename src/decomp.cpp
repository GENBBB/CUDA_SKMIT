#include "decomp.h"

#include <algorithm>

void block_range(int n, int parts, int k, int &start, int &len)
{
    int base = n / parts, rem = n % parts;
    len = base + (k < rem ? 1 : 0);
    start = k * base + std::min(k, rem);
}

static double worst_ratio(int n1, int Px, int n2, int Py)
{
    const double min_x = n1 / Px + DOMAIN_BORDER;
    const double min_y = n2 / Py + DOMAIN_BORDER;
    const double xs[2] = {min_x, min_x + (n1 % Px != 0)};
    const double ys[2] = {min_y, min_y + (n2 % Py != 0)};
    double worst = 0.0;
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) worst = std::max(worst, std::max(xs[a] / ys[b], ys[b] / xs[a]));
    return worst;
}

bool choose_split(int P, int n1, int n2, int &Px, int &Py)
{
    double best = 0.0;
    bool found = false;
    for (int px = 1; px <= P; ++px) {
        if (P % px) continue;
        int py = P / px;
        if (px > n1 || py > n2) continue;
        double r = worst_ratio(n1, px, n2, py);
        if (r <= 2.0 && (!found || r < best)) {
            found = true;
            best = r;
            Px = px;
            Py = py;
        }
    }
    return found;
}
