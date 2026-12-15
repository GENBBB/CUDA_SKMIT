#ifndef GEOMETRY_H
#define GEOMETRY_H

bool in_domain(double x, double y);

double cell_area(double xa, double xb, double ya, double yb);

inline double f_rhs(double, double) { return 1.0; }
double phi(double x, double y);

#endif
