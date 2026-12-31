// Coupled-state counterpart of Circuit in edges.cu, specialized by state count.
constexpr int N = MATRIX_ORDER;
using Entry = double;

struct Vector { double v[N]; };
struct Matrix { double v[N][N]; };

__device__ Vector apply(const Matrix& a, const Vector& x) {
    Vector y = {};
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) y.v[i] += a.v[i][j] * x.v[j];
    return y;
}

__device__ Matrix product(const Matrix& a, const Matrix& b) {
    Matrix out = {};
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < N; ++j) out.v[i][j] += a.v[i][k] * b.v[k][j];
    return out;
}

struct Flow { Matrix e, j; };

// E(t) = exp(A t), J(t) = integral E. No inverse of A, even for integrators.
__device__ Flow flow(const Matrix& a, double norm, double t) {
    int halves = 0;
    while (norm * t > 0.5) { t *= 0.5; ++halves; }
    Matrix j = {};
    for (int i = 0; i < N; ++i) j.v[i][i] = t;
    // Horner series for J/t: at ||At|| <= 1/2 the tail is below 5e-17.
    #pragma unroll 1
    for (int k = 14; k >= 2; --k) {
        j = product(a, j);
        for (int i = 0; i < N; ++i)
            for (int l = 0; l < N; ++l)
                j.v[i][l] = (i == l ? t : 0.) + (t/k)*j.v[i][l];
    }
    Matrix e = product(a, j);
    for (int i = 0; i < N; ++i) e.v[i][i] += 1.;
    while (halves--) {
        Matrix extra = product(e, j);
        for (int i = 0; i < N; ++i)
            for (int l = 0; l < N; ++l) j.v[i][l] += extra.v[i][l];
        e = product(e, e);
    }
    return {e, j};
}

// Prepend a constant segment to the remaining integral.
__device__ Matrix prepend(const Flow& first, const Matrix& rest) {
    Matrix j = product(first.e, rest);
    for (int i = 0; i < N; ++i)
        for (int l = 0; l < N; ++l) j.v[i][l] += first.j.v[i][l];
    return j;
}

__device__ double solve(Matrix a, Vector b, const double *c) {
    // Partial pivoting. A singular periodic system is not a root.
    for (int k = 0; k < N; ++k) {
        int p = k;
        for (int i = k+1; i < N; ++i)
            if (fabs(a.v[i][k]) > fabs(a.v[p][k])) p = i;
        if (!a.v[p][k] || !isfinite(a.v[p][k])) return nan("");
        for (int j = k; j < N; ++j) {
            double tmp = a.v[p][j]; a.v[p][j] = a.v[k][j]; a.v[k][j] = tmp;
        }
        double tmp = b.v[p]; b.v[p] = b.v[k]; b.v[k] = tmp;
        for (int i = k+1; i < N; ++i) {
            double ratio = a.v[i][k] / a.v[k][k];
            for (int j = k+1; j < N; ++j) a.v[i][j] -= ratio * a.v[k][j];
            b.v[i] -= ratio * b.v[k];
        }
    }
    double result = 0.;
    for (int i = N-1; i >= 0; --i) {
        for (int j = i+1; j < N; ++j) b.v[i] -= a.v[i][j] * b.v[j];
        b.v[i] /= a.v[i][i];
        result += c[i]*b.v[i];
    }
    return result;
}

struct Circuit {
    const double *ab, *c;
    double direct, delay, duty;
    int order;

    __device__ __noinline__ double edge(double f) const {
        Matrix a;
        Vector b;
        double norm = 0.;
        for (int i = 0; i < N; ++i) {
            double sum = 0.;
            for (int j = 0; j < N; ++j) {
                a.v[i][j] = ab[i*N+j];
                sum += fabs(a.v[i][j]);
            }
            norm = fmax(norm, sum);
            b.v[i] = ab[N*N+i];
        }
        double T = 1./f;
        if (!isfinite(norm) || !isfinite(T)) return nan("");
        Flow h = flow(a, norm, duty*T-delay);
        Flow l = flow(a, norm, (1.-duty)*T-delay);
        // Subtract _periodic.edges' two RHSs using K(x+y)-K(x)-K(y)=J(x)J(y).
        // J(T)(fall-rise)/2 = [Jh Jl - Eh El Jd²] B, T = h+l+2d.
        Vector rhs = apply(h.j, apply(l.j, b));
        Matrix tail = l.j;
        if (delay) {
            Flow d = flow(a, norm, delay);
            Vector lag = apply(h.e, apply(l.e, apply(d.j, apply(d.j, b))));
            for (int i = 0; i < N; ++i) rhs.v[i] -= lag.v[i];
            tail = prepend(l, prepend(d, d.j));
        }
        return 2.*(direct + solve(prepend(h, tail), rhs, c));
    }
};
