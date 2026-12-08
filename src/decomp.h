#ifndef DECOMP_H
#define DECOMP_H

const int DOMAIN_BORDER = 2;

void block_range(int n, int parts, int k, int &start, int &len);

bool choose_split(int P, int n1, int n2, int &Px, int &Py);

#endif
