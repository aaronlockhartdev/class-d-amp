// FP64 counterpart of _events.evolve. One thread owns the circuit and its transport queue.
// ORDER=0 uses runtime-sized global workspace instead of thread-local arrays.
#define INF __longlong_as_double(0x7ff0000000000000LL)
#if ORDER
constexpr int N = ORDER;
#endif

#ifdef MATRIX
using Z = double;
constexpr double eps = 64 * 2.220446049250313e-16;

__device__ double poly(const double *a, int n, double t) {
    double r = a[n];
    for (int j = n - 1; j >= 0; --j) r = r * t + a[j];
    return r;
}

struct Circuit {
#if ORDER
    double a[N * (N + 2)], c[N], x[N];
#else
    int N;
    const double *a, *c;
    double *x, *work;
#endif
    double norm;

    __device__ double mag(const double *v) const {
        double s = 0.;
#pragma unroll
        for (int j = 0; j < N; ++j) s += fabs(c[j] * v[j]);
        return s;
    }

    __device__ double segment(double u, double drive, double threshold, double sign, double limit, double tol,
                              bool edge, long long windows, double *tangent) {
        if (!N) return sign * threshold < 0 ? 0. : INF;
        if (N == 1) {
            // Monotone scalar path, including integrators and asymptotic rail approach.
            double velocity = a[0] * x[0] + a[1] * u + a[2] * drive;
            double slope = sign * c[0] * velocity;
            double f = sign * (c[0] * x[0] - threshold);
            if (edge || fabs(f) <= 0.5 * eps * fabs(threshold)) f = 0.;
            double dt = f > 0 ? 0. : INF;
            if (slope > 0 && f <= 0) {
                dt = -f / slope;
                if (a[0]) dt = a[0] * dt > -1 ? log1p(a[0] * dt) / a[0] : INF;
                if (dt > limit) dt = INF;
            }
            double span = fmin(dt, limit);
            tangent[0] *= exp(a[0] * span);
            if (velocity) x[0] += velocity * (a[0] ? expm1(a[0] * span) / a[0] : span);
            return isfinite(x[0]) ? dt : nan("");
        }
        double t = 0.;
        for (long long window = 0; window < windows; ++window) {
            double dt = norm ? fmin(limit - t, 4 / norm) : limit - t;
            if (!(dt > 0)) return nan("");
            double z = dt * norm;
            int n = z <= .25 ? 12 : z <= .7 ? 16 : z <= 1.35 ? 20 : z <= 2.19 ? 24 : z <= 3.14 ? 28 : 32;
            n = max(n, N);
#if ORDER
            double terms[33 * N], f[33], v[N], tmp[N];
#else
            double *v = work, *tmp = v + N, *terms = tmp + N, *f = terms + (n + 1) * N;
#endif
#pragma unroll
            for (int j = 0; j < N; ++j) v[j] = x[j];
            for (int k = 0; k <= n; ++k) {
                double sum = 0.;
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    terms[k * N + j] = v[j];
                    sum += c[j] * v[j];
                }
                if (!isfinite(sum)) return nan("");
                f[k] = sign * sum;
                if (k == n) break;
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    const double *row = a + j * (N + 2);
                    double inc = k == 0 ? row[N] * u + row[N + 1] * drive : 0.;
#pragma unroll
                    for (int l = 0; l < N; ++l) inc += row[l] * v[l];
                    tmp[j] = inc * (dt / (k + 1));
                }
#pragma unroll
                for (int j = 0; j < N; ++j) v[j] = tmp[j];
            }
            f[0] -= sign * threshold;
            double noise = eps * (fabs(threshold) + mag(x));
            if (edge || (!t && fabs(f[0]) <= noise)) {
                f[0] = 0.;
                edge = false;
            }
            if (!isfinite(f[0])) return nan("");
            if (f[0] > 0) return t ? nan("") : 0.;
            int k = 0;
            if (!f[0]) {
                k = 1;
                while (k <= n && fabs(f[k]) <= eps * mag(terms + k * N)) ++k;
                if (k > n) {
                    if (N >= k) return nan("");
                    k = 0;
                } else if (f[k] > 0)
                    return t ? nan("") : 0.;
                else
                    noise = eps * mag(terms + k * N);
            }
            double *b = f + k, w = 1., tail = 0.;
            int m = n - k;
            while (m > 0) {
                tail = 0.;
                for (int j = m; j > 1; --j) tail = (tail + j * fabs(b[j])) * w;
                if (b[0] + w * (b[1] + tail) < -noise || fabs(b[1]) > tail || !tail) break;
                w *= .5;
                if (w * dt <= tol) return nan("");
            }
            double right = poly(b, m, w);
            if (fabs(right) <= noise && m > 1) {
                double slope = 0., curvature = 0.;
                for (int j = m; j > 0; --j) {
                    slope = slope * w + j * b[j];
                    if (j > 1) curvature = curvature * w + j * (j - 1) * fabs(b[j]);
                }
                if (curvature && slope * slope <= 2 * curvature * noise) return nan("");
            }
            bool hit = right >= 0 && b[0] < 0;
            if (hit) {
                double lo = 0., hi = w;
                for (int iter = 0;; ++iter) {
                    if (iter >= 80) return nan("");
                    double slope = 0., value = b[m];
                    for (int j = m - 1; j >= 0; --j) {
                        slope = slope * w + value;
                        value = value * w + b[j];
                    }
                    if (!value || fabs(value) * dt <= tol * (b[1] - tail)) {
                        if (slope > 0) w = fmin(hi, fmax(lo, w - value / slope));
                        break;
                    }
                    if (value > 0)
                        hi = w;
                    else
                        lo = w;
                    double step = iter < 10 && slope > 0 ? w - value / slope : lo;
                    w = lo < step && step < hi ? step : .5 * (lo + hi);
                    if ((hi - lo) * dt <= tol || w == lo || w == hi) {
                        double left = poly(b, m, lo), end = poly(b, m, hi);
                        if (end > left) w = lo - left * (hi - lo) / (end - left);
                        break;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < N; ++j) x[j] = terms[n * N + j];
            for (int k = n - 1; k >= 0; --k) {
#pragma unroll
                for (int j = 0; j < N; ++j) x[j] = x[j] * w + terms[k * N + j];
            }
            // Horner evaluation of exp(A dt w) on the timing perturbation.
#pragma unroll
            for (int j = 0; j < N; ++j) v[j] = tangent[j];
            for (int k = n; k > 0; --k) {
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    double inc = 0.;
#pragma unroll
                    for (int l = 0; l < N; ++l) inc += a[j * (N + 2) + l] * v[l];
                    tmp[j] = tangent[j] + inc * (dt * w / k);
                }
#pragma unroll
                for (int j = 0; j < N; ++j) v[j] = tmp[j];
            }
#pragma unroll
            for (int j = 0; j < N; ++j) tangent[j] = v[j];
            if (hit) return t + dt * w;
#pragma unroll
            for (int j = 0; j < N; ++j)
                if (!isfinite(x[j])) return nan("");
            if (t + dt * w <= t) return nan("");
            t += dt * w;
            if (t >= limit) return INF;
        }
        return nan("");
    }
};

#else
constexpr double eps = 2.220446049250313e-16;
using Z = double2;

__device__ Z mul(Z a, Z b) { return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x}; }

__device__ Z advance(Z z, Z p, double t) {
    double scale = exp(p.x * t);
    if (!p.y) return {z.x * scale, z.y * scale};
    double s, c;
    sincos(p.y * t, &s, &c);
    return mul(z, {c * scale, s * scale});
}

struct Probe {
    double f, slope, bound;
};

struct Circuit {
#if ORDER
    Z p[N], c[N], x[N];
#else
    int N;
    const Z *p, *c;
    Z *x, *work;
#endif
    double u, decision, threshold;

    __device__ Probe probe(double t, bool curvature = true) const {
        double value = 0., dc = 0., tail = 0., slope = 0., bound = 0.;
        Z factor = {};
#pragma unroll
        for (int j = 0; j < N; ++j) {
            double level = p[j].x ? u : 0.;
            Z z = {x[j].x - level, x[j].y};
            if (t) {
                if (j && p[j].x == p[j - 1].x && p[j].y == -p[j - 1].y) {
                    factor.y = -factor.y;
                } else {
                    double scale = exp(p[j].x * t);
                    double s = 0., co = 1.;
                    if (p[j].y) sincos(p[j].y * t, &s, &co);
                    factor = {co * scale, s * scale};
                }
                z = mul(z, factor);
            }
            Z y = t ? Z{level + z.x, z.y} : x[j];
            value += mul(c[j], y).x;
            dc += c[j].x * level;
            Z ripple = mul(c[j], z);
            tail += ripple.x;
            Z v = mul(ripple, p[j]);
            slope += v.x;
            if (curvature) {
                Z a = mul(v, p[j]);
                bound += hypot(a.x, a.y);
            }
        }
        double f = fabs(tail) < 0.5 * fabs(dc) ? (dc - threshold) + tail : value - threshold;
        return {decision * f, decision * slope, bound};
    }

    __device__ double departure(double limit) const {
#if ORDER
        Z terms[N];
#else
        Z *terms = work;
#endif
#pragma unroll
        for (int j = 0; j < N; ++j) {
            Z v = mul(c[j], {x[j].x - (p[j].x ? u : 0.), x[j].y});
            terms[j] = {decision * v.x, decision * v.y};
        }
#pragma unroll 1
        for (int k = 0; k < 2 * N; ++k) {
            double slope = 0., scale = 0., bound = 0.;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                Z v = terms[j] = mul(terms[j], p[j]);
                slope += v.x;
                scale += hypot(v.x, v.y);
                Z a = mul(v, p[j]);
                bound += hypot(a.x, a.y);
            }
            if (!scale) return limit;
            if (fabs(slope) > 64 * eps * scale) return slope > 0 ? 0. : fmin(limit, -0.9 * slope / bound);
        }
        return nan("");
    }

    __device__ double first(double limit, double tol, bool edge, long long windows) const {
        double t = 0.;
        Probe a = probe(0.);
        if (!isfinite(a.f + a.slope + a.bound)) return nan("");
        if (N == 1) {
            if (edge || fabs(a.f) <= 16 * eps * fabs(threshold)) a.f = 0.;
            if (a.f > 0) return 0.;
            double target = decision * (u * c[0].x - threshold);
            if (target <= 0) return INF;
            double dt = -log1p(-a.f / target) / p[0].x;
            return dt <= limit ? dt : INF;
        }
        double mag = 0.;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            Z v = mul(c[j], x[j]);
            mag += hypot(v.x, v.y);
        }
        if (edge || fabs(a.f) <= 16 * eps * mag) {
            t = departure(limit);
            if (!(t > 0)) return t;
            if (t >= limit) return INF;
            a = probe(t);
        } else if (a.f > 0)
            return 0.;
        double scale = fabs(threshold) + mag;
#pragma unroll
        for (int j = 0; j < N; ++j)
            if (p[j].x) scale += hypot(c[j].x, c[j].y);
        double noise = 32 * eps * scale;
        for (long long k = 0; k < windows; ++k) {
            if (!isfinite(a.f + a.slope + a.bound) || a.f > 0) return nan("");
            double w = limit - t;
            if (a.f + w * (a.slope + 0.5 * a.bound * w) >= -noise && fabs(a.slope) <= a.bound * w) {
                // Step as far as Taylor excludes a crossing or proves monotonicity.
                double reach = fabs(a.slope) / a.bound, gap = -(a.f + noise);
                if (gap > 0) {
                    double root = sqrt(a.slope * a.slope + 2 * a.bound * gap);
                    reach = fmax(reach, a.slope > 0 ? 2 * gap / (a.slope + root) : (root - a.slope) / a.bound);
                }
                w = fmin(w, 0.999 * reach);
                if (w <= tol) return nan("");
            }
            while (a.f + w * (a.slope + 0.5 * a.bound * w) >= -noise && fabs(a.slope) <= a.bound * w) {
                w *= 0.5;
                if (w <= tol) return nan("");
            }
            double end = fmin(limit, t + w);
            if (end <= t) return nan("");
            Probe b = probe(end);
            if (!isfinite(b.f) || (fabs(b.f) <= noise && b.slope * b.slope <= 2 * b.bound * noise))
                return nan("");
            if (b.f >= 0) {
                if (a.slope <= a.bound * w) return nan("");
                double lo = t, hi = end, r = end;
                if (b.f > 0 && b.slope > 0) {
                    // Monotone bracket: interpolate the inverse with a cubic through both ends.
                    double h = b.f - a.f, v = -a.f / h;
                    double guess = lo + (hi - lo) * v * v * (3 - 2 * v);
                    guess += h * v * (1 - v) * ((1 - v) / a.slope - v / b.slope);
                    if (lo < guess && guess < hi) {
                        r = guess;
                        b = probe(r, false);
                    }
                }
                for (int i = 0; i < 80; ++i) {
                    if (!isfinite(b.f) || !(b.slope > 0)) return nan("");
                    if (!b.f) return r;
                    if (b.f > 0)
                        hi = r;
                    else
                        lo = r;
                    double next = r - b.f / b.slope;
                    if (lo <= next && next <= hi && fabs(next - r) <= tol) return next;
                    if (hi - lo <= tol) return (lo + hi) * 0.5;
                    r = lo < next && next < hi ? next : (lo + hi) * 0.5;
                    b = probe(r, false);
                }
                return nan("");
            }
            if (end == limit) return INF;
            t = end;
            a = b;
        }
        return nan("");
    }
};

#endif

__device__ double feedback(const Circuit &m) {
#if !ORDER
    int N = m.N;
#endif
    double value = 0.;
#pragma unroll
    for (int j = 0; j < N; ++j) {
#ifdef MATRIX
        value += m.c[j] * m.x[j];
#else
        value += mul(m.c[j], m.x[j]).x;
#endif
    }
    return value;
}

extern "C" __global__ void simulate(const Z *p, const Z *c, Z *states, const double *delays,
                                    const double *levels, const double *steps, const double *direct,
                                    const double *pending, const bool *on_edge, double *events,
                                    double *shifts, double *summary, double duration, double tol, long long windows, int rows,
                                    int capacity, int stride, int prefix, int changes,
                                    int order, Z *workspace, int pitch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    Circuit m;
    double worst = 0., peak = 0.;
    unsigned noise = 123456789;
    shifts += i;
#if ORDER
    Z tangent[N] = {};
#else
    int N = m.N = order;
    Z *saved = workspace + i * pitch;
    Z *tangent = saved + N;
    for (int j = 0; j < N; ++j) tangent[j] = {};
    m.work = tangent + N;
    m.x = states + i * N;
    m.c = c + i * N;
#ifdef MATRIX
    m.a = p + i * (N + 2) * (N + 2);
#else
    m.p = p + i * N;
#endif
#endif
#ifdef MATRIX
    m.norm = 0.;
#endif
#pragma unroll
    for (int j = 0; j < N; ++j) {
#ifdef MATRIX
        double norm = 0.;
#pragma unroll
        for (int l = 0; l < N + 2; ++l) {
#if ORDER
            m.a[j * (N + 2) + l] = p[(i * (N + 2) + j) * (N + 2) + l];
#endif
            if (l < N) norm += fabs(m.a[j * (N + 2) + l]);
        }
        m.norm = fmax(norm, m.norm);
#elif ORDER
        m.p[j] = p[N * i + j];
#endif
#if ORDER
        m.c[j] = c[N * i + j];
        m.x[j] = states[N * i + j];
#endif
    }
    double delay = delays[i], d = direct[i], t = 0., u = levels[i], decision = prefix % 2 ? -u : u;
    bool edge = on_edge[i];
    events += i;
    steps += 3 * changes * i;
    if (prefix) pending += prefix * i;
    int count = 0, head = 0, step = 0, status = 0;
    while (t < duration) {
        double bridge = head < prefix ? pending[head] :
            (head - prefix < count ? events[(head - prefix) * stride] + delay : INF);
        double change = step + 1 < changes ? steps[3 * step + 3] : INF;
        double deadline = fmin(duration, fmin(bridge, change)), span = deadline - t;
        double threshold = steps[3 * step + 1] - d * u;
        // A failed segment returns the last committed state, including on EVENT_LIMIT.
#if ORDER
        Z saved[N];
#endif
#pragma unroll
        for (int j = 0; j < N; ++j) saved[j] = m.x[j];
#ifdef MATRIX
        double dt = m.segment(u, steps[3 * step + 2], threshold, decision, span, tol, edge, windows, tangent);
#else
        m.u = u;
        m.decision = decision;
        m.threshold = threshold;
        double dt = m.first(span, tol, edge, windows);
        if (dt > 0) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                double level = m.p[j].x ? u : 0.;
                Z factor = advance({1., 0.}, m.p[j], fmin(dt, span));
                Z z = mul({m.x[j].x - level, m.x[j].y}, factor);
                tangent[j] = mul(tangent[j], factor);
                m.x[j] = {level + z.x, z.y};
            }
        }
#endif
        double at = dt >= span ? deadline : fmin(deadline, t + dt);
        bool crossing = isfinite(dt), jump = at == bridge && d != 0.;
        if (isnan(dt)) {
            status = 1;
        } else {
            // Evaluate coincident drive and bridge jumps at their joint right limit.
            if (at == change || jump) {
                double value = feedback(m) + d * (jump ? -u : u);
                crossing = decision * (value - steps[3 * (step + (at == change)) + 1]) > 0.;
            }
            if (crossing) {
                double last = count ? events[(count - 1) * stride] + delay : (prefix ? pending[prefix - 1] : -INF);
                if (count >= capacity) status = 2;
                else if ((count && at <= events[(count - 1) * stride]) ||
                         (delay > 0 && at + delay <= at) || at + delay <= last) status = 1;
            }
        }
        if (status) {
#pragma unroll
            for (int j = 0; j < N; ++j) m.x[j] = saved[j];
            break;
        }
        if (crossing) {
            double shift = 0.;
            if (at != change) {
                if (jump) {
                    if (head >= prefix) shift = shifts[(head - prefix) * stride];
                } else if (!at) {
                    shift = 1.;
                } else {
                    double f = -threshold, slope = 0., scale = fabs(threshold), delta = 0.;
#pragma unroll
                    for (int j = 0; j < N; ++j) {
#ifdef MATRIX
                        const double *row = m.a + j * (N + 2);
                        double v = row[N] * u + row[N + 1] * steps[3 * step + 2];
#pragma unroll
                        for (int l = 0; l < N; ++l) v += row[l] * m.x[l];
                        slope += m.c[j] * v;
                        f += m.c[j] * m.x[j];
                        scale += fabs(m.c[j] * m.x[j]);
                        delta += m.c[j] * tangent[j];
#else
                        Z z = m.x[j], weight = m.c[j];
                        f += mul(weight, z).x;
                        double level = m.p[j].x ? u : 0.;
                        z.x -= level;
                        slope += mul(mul(weight, m.p[j]), z).x;
                        scale += (fabs(weight.x) + fabs(weight.y)) * (fabs(z.x) + fabs(z.y) + fabs(level));
                        delta += mul(weight, tangent[j]).x;
#endif
                    }
                    double error = (fabs(f) + 32 * 2.220446049250313e-16 * scale) / fabs(slope);
                    bool valid = decision * slope > 0. && isfinite(slope) && isfinite(error);
                    worst = valid ? fmax(worst, error) : INF;
                    noise ^= noise << 13;
                    noise ^= noise >> 17;
                    noise ^= noise << 5;
                    shift = valid ? (noise & 1 ? 1. : -1.) - delta / slope : INF;
                }
            }
            shifts[count * stride] = shift;
            peak = isfinite(shift) ? fmax(peak, fabs(shift)) : INF;
        }
        t = at;
        if (t == change) ++step;
        edge = crossing && t != change && dt > 0 && !jump;
        if (crossing) {
            events[count++ * stride] = t;
            decision = -decision;
        }
        if (t == bridge || (crossing && !delay)) {
            if (head >= prefix) {
                double change_time = 2 * u * shifts[(head - prefix) * stride];
#pragma unroll
                for (int j = 0; j < N; ++j) {
#ifdef MATRIX
                    tangent[j] += m.a[j * (N + 2) + N] * change_time;
#else
                    if (m.p[j].x) {
                        tangent[j].x -= m.p[j].x * change_time;
                        tangent[j].y -= m.p[j].y * change_time;
                    }
#endif
                }
            }
            u = -u;
            ++head;
            if (d) {
                edge = false;
                if (!delay && decision * (feedback(m) + d * u - steps[3 * step + 1]) > 0) {
                    status = 1;
                    break;
                }
            }
        }
    }
#if ORDER
#pragma unroll
    for (int j = 0; j < N; ++j) states[N * i + j] = m.x[j];
#endif
    double *s = summary + 9 * i;
    s[0] = status;
    s[1] = t;
    s[2] = u;
    s[3] = step;
    s[4] = count;
    s[5] = head;
    s[6] = worst;
    s[7] = peak;
    s[8] = edge;
}
