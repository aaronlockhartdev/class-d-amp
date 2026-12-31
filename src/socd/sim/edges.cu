#ifndef MATRIX_ORDER
using Entry = double2;
// FP64 scalar form of _modal.edge_error. q always has nonpositive real part.
__device__ double2 mul(double2 a, double2 b) {
    return make_double2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
}

__device__ double2 divide(double2 a, double2 b) {
    // Scaled complex division avoids squaring large denominator values.
    if (fabs(b.x) >= fabs(b.y)) {
        const double r = b.y / b.x, d = b.x + r*b.y;
        return make_double2((a.x + r*a.y) / d, (a.y - r*a.x) / d);
    }
    const double r = b.x / b.y, d = b.y + r*b.x;
    return make_double2((a.x*r + a.y) / d, (a.y*r - a.x) / d);
}


__device__ double2 em1(double2 q, double t) {
    double x = q.x*t, y = q.y*t;
    if (!y) return make_double2(expm1(x), 0.);
    double s, c;
    sincos(y, &s, &c);
    if (x < -0.5 || fabs(y) > 0.5) {
        double a = exp(x);
        return make_double2(a*c - 1., a*s);
    }
    double u = sin(0.5*y);
    return make_double2(expm1(x)*c - 2*u*u, exp(x)*s);
}

struct Circuit {
    const double2 *p, *c;
    double direct, delay, duty;
    int order;

    __device__ double edge(double f) const {
        double T = 1./f, high = duty*T, low = (1.-duty)*T;
        double error = direct;
        for (int j = 0; j < order; ++j) {
            double2 q = p[j];
            if (!q.x && !q.y) {
                error += c[j].x*(duty*low - delay);
                continue;
            }
            bool growing = q.x > 0.;
            if (growing) q = make_double2(-q.x, -q.y);
            double2 a = em1(q, high-delay), b = em1(q, low-delay), d = em1(q, delay);
            double2 ab = mul(a,b), dd = mul(d,d);
            if (growing) {
                d.x += 1.;
                ab = mul(ab, mul(d,d));
            } else {
                a.x += 1.; b.x += 1.;
                dd = mul(dd, mul(a,b));
            }
            double2 num = make_double2(dd.x-ab.x, dd.y-ab.y);
            if (growing) num = make_double2(-num.x, -num.y);
            error += divide(mul(c[j], num), em1(q, T)).x;
        }
        return 2.*error;
    }
};

#define ROW_STRIDE order
#else
#define ROW_STRIDE (MATRIX_ORDER * (MATRIX_ORDER + 1))
#endif

#define PARAMS const Entry *p, const Entry *c, const double *direct, const double *delay, \
               const double *duty, const double *grid, const int2 *ids, int order, int width
#define LOAD_ROW(i) const int2 id = ids[i]; const int stride = ROW_STRIDE; \
    const Circuit circuit{p+id.x*stride, c+id.x*order, direct[id.x], delay[id.x], duty[i], order}; \
    const double* axis = grid + id.y*width

// Adjacent tiles share one endpoint. Compact both crossing directions on device.
// counts[0] is the number of hits, counts[1 + row] that row's nonfinite samples.
extern "C" __global__ void bracket(PARAMS, int2 *hits, int *counts) {
    __shared__ double edge[257];
    const int row = blockIdx.y, lane = threadIdx.x, j = blockIdx.x*256 + lane;
    LOAD_ROW(row);
    if (j < width) edge[lane] = circuit.edge(axis[j]);
    if (lane == 0 && j+256 < width) edge[256] = circuit.edge(axis[j+256]);
    __syncthreads();
    if (j >= width) return;
    double a = edge[lane];
    if (!isfinite(a)) { atomicAdd(counts+1+row, 1); return; }
    if (a == 0. || (j+1 < width && ((a < 0 && edge[lane+1] > 0) || (a > 0 && edge[lane+1] < 0))))
        hits[atomicAdd(counts, 1)] = make_int2(row, j);
}

extern "C" __global__ void refine(PARAMS, const int2 *hits, int size, double tol, double2 *out) {
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= size) return;
    const int row = hits[k].x, j = hits[k].y;
    LOAD_ROW(row);
    double lo = axis[j], left = circuit.edge(lo);
    if (!left) { out[k] = make_double2(row, lo); return; }
    double hi = axis[j+1], right = circuit.edge(hi);
    for (int i = 0; i < 80 && hi-lo > tol*lo; ++i) {
        double mid = (hi+lo)*.5;
        if (i < 8) {
            double guard = .5*tol*lo;
            mid = fmax(lo+guard, fmin(hi-guard, lo+(hi-lo)*(left/(left-right))));
        }
        double v = circuit.edge(mid);
        if (!isfinite(v)) { out[k] = make_double2(row, nan("")); return; }
        if (!v) { lo = hi = mid; break; }
        if ((v < 0) == (left < 0)) { lo = mid; left = v; }
        else { hi = mid; right = v; }
    }
    out[k] = make_double2(row, hi-lo <= tol*lo ? (lo+hi)*.5 : nan(""));
}
