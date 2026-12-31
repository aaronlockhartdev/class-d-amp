// One block per requested coefficient. Edges include inherited toggles and transport delay.
extern "C" __global__ void integrate(const double *edges, int stride, const double *rows,
                                     const double *hz, int lines, double2 *out) {
    int lane = threadIdx.x, i = blockIdx.x / lines;
    const double *row = rows + 5*i;
    const double *t = edges + int(row[0])*stride;
    int n = int(row[1]);
    double level = row[2], start = row[3], end = row[4];
    double w = 3.141592653589793 * hz[blockIdx.x];
    double2 sum = {};
    for (int j = lane; j <= n; j += blockDim.x) {
        double b = j < n ? t[j] : end;
        if (b <= start) continue;
        double a = j ? fmax(start, t[j-1]) : start;
        double area = (j % 2 ? -level : level) * (w ? sin(w*(b-a))/w : b-a);
        double s, c;
        sincos(-w*((a-start)+(b-start)), &s, &c);
        sum.x += area*c;
        sum.y += area*s;
    }
    __shared__ double2 work[128];
    work[lane] = sum;
    for (int step = 64; step; step /= 2) {
        __syncthreads();
        if (lane < step) {
            work[lane].x += work[lane+step].x;
            work[lane].y += work[lane+step].y;
        }
    }
    if (!lane) out[blockIdx.x] = {work[0].x/(end-start), work[0].y/(end-start)};
}
