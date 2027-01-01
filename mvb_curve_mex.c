/* F = mvb_curve_mex(M, Af, Aw, t)
 * Functions of an elastic basis ("jfpcah" without the SRVF) from their coefficients, compiled:
 * the same as basisSetupElastic's toFunctions of Ycenter + M * basis.
 *   M    coefficients, functions x basis components (K)
 *   Af   [basis of the aligned functions; their mean], (K + 1) x time points
 *   Aw   the same for the log-derivatives of the warping functions, without the weight C
 *   t    time points
 *   F    functions x time points
 * Called by mvbMean.m.  Compile with buildtool mex. */
#include <math.h>
#include "mex.h"

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    (void) nlhs;
    if (nrhs != 4) mexErrMsgIdAndTxt("mvBayes:curve", "Four inputs are needed.");
    for (int i = 0; i < 4; i++)
        if (mxIsComplex(prhs[i]) || mxIsSparse(prhs[i]) || !mxIsDouble(prhs[i])) mexErrMsgIdAndTxt("mvBayes:curve", "Inputs must be real, full and double.");
    const int n = (int) mxGetM(prhs[0]), K = (int) mxGetN(prhs[0]), N = (int) mxGetNumberOfElements(prhs[3]);
    if (N < 2 || mxGetM(prhs[1]) != (size_t) K + 1 || mxGetM(prhs[2]) != (size_t) K + 1 || mxGetN(prhs[1]) != (size_t) N || mxGetN(prhs[2]) != (size_t) N)
        mexErrMsgIdAndTxt("mvBayes:curve", "The sizes of the inputs do not agree.");
    const double *M = mxGetPr(prhs[0]), *Af = mxGetPr(prhs[1]), *Aw = mxGetPr(prhs[2]), *t = mxGetPr(prhs[3]);
    plhs[0] = mxCreateDoubleMatrix(n, N, mxREAL);
    double *m = (double *) mxMalloc(((size_t) K + 1 + 3 * (size_t) N) * sizeof(double)), *f = m + K + 1, *w = f + N, *g = w + N, *out = mxGetPr(plhs[0]);
    m[K] = 1;                                       /* the mean has weight 1 */
    for (int j = 0; j < n; j++) {
        double top = -INFINITY, was = 0;
        for (int l = 0; l < K; l++) m[l] = M[(size_t) l * n + j];
        for (int i = 0; i < N; i++) {
            const double *a = Af + (size_t) i * (K + 1), *b = Aw + (size_t) i * (K + 1);
            double u = 0, v = 0;
            for (int l = 0; l <= K; l++) { u += a[l] * m[l];  v += b[l] * m[l]; }
            f[i] = u;  w[i] = v;  if (v > top) top = v;
        }
        for (int i = 0; i < N; i++) {               /* the warp; slopes at least 1e-8 of the largest, as toFunctions has it */
            const double e = fmax(exp(w[i] - top), 1e-8);
            g[i] = i > 0 ? g[i - 1] + was + e : 0;
            was = e;
        }
        const double total = g[N - 1], t0 = t[0], span = t[N - 1] - t[0];
        for (int i = 0; i < N; i++) g[i] = t0 + span * (g[i] / total);
        g[N - 1] = t[N - 1];
        for (int i = 0, k = 0; i < N; i++) {        /* f(gam(s)) is the aligned function at s: interpolate */
            while (k < N - 2 && g[k + 1] <= t[i]) k++;
            out[(size_t) i * n + j] = f[k] + (f[k + 1] - f[k]) * ((t[i] - g[k]) / (g[k + 1] - g[k]));
        }
    }
    mxFree(m);
}
