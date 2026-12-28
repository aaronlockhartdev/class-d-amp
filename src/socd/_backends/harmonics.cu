// Only edge_signs uses single precision. Refinement always starts from FP64 endpoints.
constexpr double tau = 6.2831853071795864769;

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

__device__ double2 product(const double2* roots, int n, double w, double2* derivative) {
    double2 v = roots[n-1], dv = make_double2(0., 0.);
    for (int k = 0; k < n-1 && isfinite(roots[k].x); ++k) {
        const double2 factor = make_double2(-roots[k].x, w-roots[k].y);
        if (derivative) {
            dv = mul(dv, factor);
            dv.x += v.x;
            dv.y += v.y;
        }
        v = mul(v, factor);
    }
    if (derivative) *derivative = dv;
    return v;
}

struct Circuit {
    const double2 *num, *den;
    int nn, nd;
    double delay, direct;

    __device__ double2 dynamic(double w, double2* derivative = nullptr) const {
        double2 dn, dd;
        double2 n = product(num, nn, w, derivative ? &dn : nullptr);
        double2 d = product(den, nd, w, derivative ? &dd : nullptr);
        double2 ratio = divide(n, d), phase;
        sincos(-w*delay, &phase.y, &phase.x);
        double2 value = mul(make_double2(-ratio.x-direct, -ratio.y), phase);
        if (derivative) {
            double2 t = mul(ratio, dd);
            t = mul(phase, divide(make_double2(t.x-dn.x, t.y-dn.y), d));
            *derivative = make_double2(-w*(t.y-delay*value.y), w*(t.x-delay*value.x));
        }
        return value;
    }
};

__device__ double level(double phase, double duty, double shift) {
    double t = phase - shift;
    t -= floor(t);
    return t >= 1e-12 && (t < duty || fabs(t-duty) < 1e-12) ? 1. : -1.;
}

__device__ double jump(double direct, double shift, double duty) {
    return direct == 0 ? 0 : (tau/8)*direct*(level(0, duty, shift) - level(duty, duty, shift));
}

extern "C" __global__ void response(const double2* num, int nn, const double2* den, int nd,
                                    const double* delay, const double* direct,
                                    const double* grid, int width, int harmonics, int size, double* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    const int k = i % width, row = (i / width) / harmonics, h = (i / width) % harmonics;
    const Circuit c{num + row*nn, den + row*nd, nn, nd, delay[row], direct[row]};
    const double f = grid[row*width + k];
    if (f == 0.) { out[i] = 0.; return; }  // Padded columns have no physical frequency.
    const double2 v = c.dynamic(f * (tau * (h+1)));
    out[i] = isfinite(v.x) && isfinite(v.y) ? v.y : nan("");
}

extern "C" __global__ void weights(const double* duties, int H, int size, double* out) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= size) return;
    const int n = i % H + 1;
    out[i] = (1. - cos(tau*duties[i/H]*n)) / n;
}

// Reuse each table entry across a tile of duties. The frequency axis is contiguous.
extern "C" __global__ void edges(const double* table, const double* grid, const int* lengths,
                                 int rows, int width, int H, const double* delay, const double* direct,
                                 const double* duties, int D, int stride, const double* weights,
                                 double* edge, int* bad) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x, row = i / width, k = i % width;
    if (row >= rows || k >= lengths[row]) return;
    constexpr int tile = 8;
    int j = blockIdx.y*tile;
    int base = row*stride + j;
    double sum[tile] = {};
    for (int h = 0; h < H; ++h) {
        const double v = table[(row*H+h)*width+k];
        #pragma unroll
        for (int l = 0; l < tile; ++l)
            sum[l] += v * weights[(base+l)*H+h];
    }
    for (int l = 0; l < tile && j+l < D; ++l) {
        int sample = row*D+j+l;
        double x = sum[l] + jump(direct[row], delay[row]*grid[i], duties[base+l]);
        edge[sample*width+k] = x;
        if (!isfinite(x)) atomicExch(bad+sample, 1);
    }
}

// A block shares 16 duty weight vectors across 128 frequencies, 32 harmonics at a time.
extern "C" __global__ void edge_signs(const double* table, const double* grid, const int* lengths,
                                     int rows, int width, int H, const double* delay, const double* direct,
                                     const double* duties, int D, int stride, const double* weights,
                                     signed char* signs) {
    constexpr int tile = 16, chunk = 32;
    const int blocks = (width+127)/128, row = blockIdx.x/blocks;
    const int k = (blockIdx.x%blocks)*128 + threadIdx.x;
    const int j = blockIdx.y*tile, base = row*stride + j;
    __shared__ float w[tile][chunk];
    float sum[tile] = {}, magnitude[tile] = {};
    for (int start = 0; start < H; start += chunk) {
        __syncthreads();
        #pragma unroll
        for (int p = threadIdx.x; p < tile*chunk; p += 128) {
            int l = p/chunk, h = start + p%chunk;
            w[l][p%chunk] = j+l < D && h < H ? weights[(base+l)*H+h] : 0.;
        }
        __syncthreads();
        for (int q = 0; q < chunk && start+q < H; ++q) {
            float v = k < width ? table[(row*H+start+q)*width+k] : 0.;
            #pragma unroll
            for (int l = 0; l < tile; ++l) {
                sum[l] += v*w[l][q];
                magnitude[l] += fabsf(v)*w[l][q];  // All edge weights are nonnegative.
            }
        }
    }
    if (k >= lengths[row]) return;
    for (int l = 0; l < tile && j+l < D; ++l) {
        double x = sum[l] + jump(direct[row], delay[row]*grid[row*width+k], duties[base+l]);
        // Cover rounding of both operands and H fused additions, plus FP32 underflow.
        double error = (2e-6 + H*2e-7)*magnitude[l] + H*1e-37;
        signs[(row*D+j+l)*width+k] = isfinite(x) && fabs(x) > error ? (x > 0 ? 1 : -1) : 0;
    }
}

// Recompute uncertain samples, their neighbors and both sides of every sign change.
// Only the sign matters elsewhere; no approximate magnitude enters the secant step.
extern "C" __global__ void verify_edges(const double* table, const double* grid, const int* lengths,
                                       int rows, int width, int H, const double* delay, const double* direct,
                                       const double* duties, int D, int stride, const double* weights,
                                       const signed char* signs, double* edge, int* bad) {
    const int blocks = (width+127)/128, sample = blockIdx.x/blocks, row = sample/D;
    const int j = row*stride + sample%D, lane = threadIdx.x%32;
    const int start = (blockIdx.x%blocks)*128 + (threadIdx.x/32)*32;
    const int k = start+lane, i = sample*width+k, n = lengths[row];
    // Adaptive padding has zero duty and cannot bracket a root.
    if (duties[j] == 0.) {
        if (k < n) edge[i] = 0.;
        return;
    }
    bool redo = false;
    if (k < n) {
        int sign = signs[i];
        redo = !sign || (k > 0 && signs[i-1] != sign) || (k+1 < n && signs[i+1] != sign);
        if (!redo) edge[i] = sign;
    }
    unsigned pending = __ballot_sync(0xffffffff, redo);
    while (pending) {
        int p = start + __ffs(pending) - 1;
        double s = 0.;
        for (int h = lane; h < H; h += 32)
            s += table[(row*H+h)*width+p]*weights[j*H+h];
        for (int delta = 16; delta; delta /= 2) s += __shfl_down_sync(0xffffffff, s, delta);
        if (!lane) {
            s += jump(direct[row], delay[row]*grid[row*width+p], duties[j]);
            edge[sample*width+p] = s;
            if (!isfinite(s)) atomicExch(bad+sample, 1);
        }
        pending &= pending-1;
    }
}

extern "C" __global__ void brackets(const double* edge, int width, const int* lengths, int D,
                                    int size, const int* bad, bool* found) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= size) return;
    int k = i % width, n = lengths[(i / width) / D];
    found[i] = false;
    if (k == 0 || k >= n || bad[i/width] || edge[i-1] == 0.) return;
    double direction = edge[i-1] > 0 ? 1. : -1.;
    if (direction*edge[i] > 0) return;
    if (edge[i] == 0 && k+1 < n && direction*edge[i+1] >= 0) return;
    found[i] = true;
}

// One block per bracket; one full warp per 16 checks on each half cycle.
constexpr int lanes = 2 * POINTS;
__device__ double sum_block(double x) {
    __shared__ double partial[lanes/32];
    for (int delta = 16; delta; delta /= 2) x += __shfl_down_sync(0xffffffff, x, delta);
    __syncthreads();
    if (threadIdx.x % 32 == 0) partial[threadIdx.x/32] = x;
    __syncthreads();
    x = 0.;
    for (int i = 0; i < lanes/32; ++i) x += partial[i];
    return x;
}

extern "C" __global__ void refine(const double2* num, int nn, const double2* den, int nd,
                                  const double* delay, const double* direct, const double* grid,
                                  int width, int H, const double* duties, int D, int stride, const double* weights,
                                  const double* edge, const long long* indices, double rtol, double* out) {
    const int tid = threadIdx.x, i = indices[blockIdx.x], sample = i / width;
    const int row = sample / D, j = row*stride + sample % D, k = row*width + i % width;
    const Circuit c{num + row*nn, den + row*nd, nn, nd, delay[row], direct[row]};
    const double duty = duties[j];
    out += blockIdx.x*7LL;
    double lo = grid[k-1], hi = grid[k], left = edge[i-1], right = edge[i];
    const double direction = left > 0 ? 1. : -1.;
    double mid, residual;
    for (int it = 0; it < 64; ++it) {
        mid = lo + (hi-lo)/2;
        if (it < 8 && hi-lo > rtol*mid && left != right) {
            double estimate = lo + (hi-lo)*(left/(left-right));
            double guard = 0.5*rtol*lo;
            estimate = fmin(fmax(estimate, lo+guard), hi-guard);
            if (lo < estimate && estimate < hi) mid = estimate;
        }
        double s = 0.;
        for (int h = tid; h < H; h += lanes)
            s += c.dynamic(mid*(tau*(h+1))).y * weights[j*H+h];
        residual = sum_block(s) + jump(c.direct, c.delay*mid, duty);
        if (hi-lo <= rtol*mid || mid == lo || mid == hi || !isfinite(residual)) break;
        if (direction*residual < 0) { hi = mid; right = residual; }
        else { lo = mid; left = residual; }
    }
    if (tid == 0) { out[0] = sample; out[1] = nan(""); }
    if (!isfinite(residual) || hi-lo > rtol*mid) return;

    // Implicit derivative of the edge equality, and Horner evaluation of the
    // comparator waveform. Tile backwards so shared storage is independent of H.
    const double shift = c.delay*mid;
    const double span = tid < POINTS ? duty : 1-duty;
    const double fraction = .005 + .99*(tid % POINTS)/(POINTS-1);
    const double phase = (tid < POINTS ? 0. : duty) + span*fraction;
    double2 z, v = make_double2(0., 0.);
    sincos(tau*phase, &z.y, &z.x);
    double dc = 0., scale = 0., rh = 0., rf = 0., vh = 0., vf = 0.;
    __shared__ double2 coeff[lanes];
    for (int start = ((H-1)/lanes)*lanes; start >= 0; start -= lanes) {
        const int h = start + tid;
        if (h < H) {
            double2 deriv, a = c.dynamic(mid*(tau*(h+1)), &deriv);
            double sn, cs;
            sincos(tau*(h+1)*duty, &sn, &cs);
            double w = weights[j*H+h];
            double2 dcw = make_double2(-sn/(h+1)*(4/tau), w*(4/tau));
            coeff[tid] = mul(a, dcw);
            dc += coeff[tid].x;
            scale += hypot(a.x,a.y)*w;
            rh += tau*sn*a.y;
            rf += w*deriv.y;
            vh -= 4*(cs*a.x + sn*a.y);
            vf += mul(dcw, deriv).x;
        }
        __syncthreads();
        for (int p = min(H-start, lanes)-1; p >= 0; --p)
            v = make_double2(fma(v.x, z.x, fma(-v.y, z.y, -coeff[p].x)),
                             fma(v.y, z.x, fma(v.x, z.y, -coeff[p].y)));
        __syncthreads();
    }
    // Horner now accumulates z*v - coeff; apply the common first-harmonic factor once.
    v = mul(v, z);
    scale = sum_block(scale) + fabs(c.direct)*(tau/2);
    if (!isfinite(scale) || fabs(residual) > 1e-7*scale) return;
    dc = sum_block(dc) + c.direct*(2*duty-1-level(0., duty, shift));
    dc = duty == .5 ? 0. : dc + (4/tau)*residual;  // Mean of both edge thresholds.
    rh = sum_block(rh);
    rf = sum_block(rf);
    vh = sum_block(vh) + 2*c.direct;
    vf = sum_block(vf);
    __shared__ double room[lanes];
    double voltage = v.x + c.direct*(level(phase, duty, shift) - (2*duty-1));
    room[tid] = (tid < POINTS ? 1. : -1.)*(voltage+dc);
    __syncthreads();
    if (tid != 0) return;
    const double t = shift-floor(shift);
    const bool coincident = c.direct != 0. && c.delay > 0. &&
        fmin(fmin(t,1-t),fmin(fabs(t-duty),fabs(t+duty-1))) < 1e-9;
    double slope = vh - vf*rh/rf;
    out[1] = mid;
    out[2] = dc;
    out[3] = rf == 0. || coincident || slope == 0. ? nan("") : 2./slope;
    out[6] = direction;
    constexpr int trim = (POINTS-1 + 21)/22;  // First sample at or beyond 5%.
    out[4] = fmin(room[POINTS-1]/(.005*duty), room[lanes-1]/(.005*(1-duty)));
    out[5] = room[trim];
    for (int p = 0; p < lanes; ++p) {
        if (!isfinite(room[p]) || room[p] <= 0.) {
            out[4] = nan(""); out[5] = room[p]; break;
        }
        if (p%POINTS >= trim && p%POINTS < POINTS-trim) out[5] = fmin(out[5],room[p]);
    }
}
