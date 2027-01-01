[![Pipeline Status](https://github.com/sandialabs/mvBayes_matlab/actions/workflows/matlab.yml/badge.svg)](https://github.com/sandialabs/mvBayes_matlab/actions/workflows/matlab.yml)

# mvBayes

![](logo.png)

A MATLAB implementation of the multivariate Bayesian regression (mvBayes) framework. Decomposes a multivariate/functional response using a user-specified orthogonal basis decomposition, and then models each basis component independently using an arbitrary user-specified (univariate) Bayesian regression model. Includes prediction and plotting methods.


## Examples
* [Friedman Example](example.m) - An extension of the "Friedman function" to functional response. The Bayesian regression model here is BASS (Bayesian Adaptive Smoothing Splines)


### Installation
------------------------------------------------------------------------------
1. Download zip or tar.gz of package or clone repository
------------------------------------------------------------------------------

### Basis types

`basisType` may be:

| value        | basis                                                        | notes |
|--------------|--------------------------------------------------------------|-------|
| `"pca"`      | principal components (default)                               | `nBasis` optional |
| `"bspline"`  | cubic B-splines, interior knots at quantiles of the index     | `nBasis` required, >= 3; uses `spcol` |
| `"legendre"` | Legendre polynomials of degree 1 ... `nBasis`                 | `nBasis` required, rounded up to even |
| `"custom"`   | a basis you supply via `customBasis` (k x nMV)                | orthonormalized if it is not already |
| `"pns"`      | principal nested spheres                                      | requires fdasrvf |

### Elastic (joint amplitude and phase) bases

`mvBayesElastic` models functions that vary in both height and timing, using
principal components of the aligned functions and warping functions jointly
(requires fdasrvf):

```matlab
warpData = fdawarp(Y', time);
warpData = warpData.time_warping();
fit = mvBayesElastic(@bass, X, Y, 'warpData', warpData);

pred = fit.predict(Xtest, 'idxSamples', 'final');       % 1 x nTest x nMV
Yhat = fit.basisInfo.toFunctions(squeeze(pred));        % nTest x M
```

`basisType` is `"jfpcah"` (default, log-derivative transform of the warping
functions) or `"jfpca"` (shooting vectors). `predict` returns joint
`[aligned function, C*warping]` vectors; `toFunctions` maps them to functions on
the original time scale. `mvSobol` computes indices for those functions. Pass
`'warpData'` to `mvCV` to cross-validate an elastic model.

### A fast mean at one input at a time

A fitted model can stand in for a simulator, for example in a calibration, which
needs its mean at one input at a time and many times over:

```matlab
m = fit.meanPredictor();      % averages over 100 samples; fit.meanPredictor(n) for n
m.predict(x)                  % nTest x nMV; for mvBayesElastic, functions on the original time scale
```

It takes the mean of the basis coefficients, so it is a fixed function of `x`.
It works with every regression model. One that has a faster way to its posterior
mean can offer a method `meanPredictor(model, models, idxSamples)`, which
`help mvbMean` describes; otherwise `predict` is used. `buildtool mex` compiles
the step from coefficients to functions for elastic bases, which is optional.

### Cross-validation

`mvCV` (and `mvCVMF` for multi-fidelity models) reports out-of-sample RMSE,
R-squared, CRPS, energy score, and interval coverage, width and score:

```matlab
out = mvCV(@bass, X, Y, 'kFolds', 5, 'intervalType', 'extdepth');
```

`intervalType` is `"euclidean"` (default, distance from the posterior median) or
`"extdepth"` (simultaneous central region given by extremal depth). `crps` is the
pointwise CRPS averaged over responses; `energyScore` is the multivariate score.

### Parallel fitting

Pass `nCores` to fit the independent component models in parallel:

```matlab
fit = mvBayes(@bass, X, Y, 'basisType', 'bspline', 'nBasis', 10, 'nCores', 4);
```

`nCores` is clamped to the number of components and to the cores on the
machine. Parallel fitting uses `parfor`, so it requires the Parallel Computing
Toolbox; without it the fit runs serially. `predict` also accepts `nCores`, but
leave it at 1 unless `bayesModel`'s own `predict` is single-threaded.

### Dependencies

Core functionality requires the Statistics and Machine Learning Toolbox
(`sobolset`, `scramble` for Sobol' sampling; `pdist2`, `tiedrank` for
cross-validation metrics).

`basisType="bspline"` uses `spcol` from the Curve Fitting Toolbox. Without that
toolbox it falls back to an equivalent Cox-de Boor recursion, so the B-spline
basis works either way.

`nCores > 1` requires the Parallel Computing Toolbox; without it, fitting runs
serially.

Three optional features require external packages on the MATLAB path:

* `basisType="pns"` requires [fdasrvf_MATLAB](https://github.com/jdtuck/fdasrvf_MATLAB)
  (`fastpns`, `fastPNSe2s`, `PNSs2e`).
* `mvBayesElastic` requires fdasrvf_MATLAB as well (`fdawarp`).
* Closed-form Sobol' indices for BASS models require
  [bass_matlab](https://github.com/sandialabs/bass_matlab) (`BassBasis`,
  `sobolBasis`). Without it, `mvSobol` falls back to Monte Carlo.

## References


************

Author: Gavin Q. Collins and J. Derek Tucker
Sandia National Laboratories

### Tests

```matlab
results = runtests('tests')     % or: buildtool test
```

`tests/BasisTest.m` checks the basis constructions against reference values in
`tests/data/basisReference.mat`, generated by the Python implementation
(`mvBayesPy` v1.0.4) and, for the B-spline basis, directly by `patsy.bs`. It
also verifies that the `spcol` and fallback code paths agree.

The remaining test classes cover the rest of the package:

| test class          | covers |
|---------------------|--------|
| `ScoringTest.m`     | `crps`, `energy_score`, `extremalDepth`, `extdepthCoverage`, `compute_r2`, `compute_r2_field`, `orthogonalize`, `isOrthogonal` |
| `InternalTest.m`    | the `mvbInternal` static helpers |
| `SamplesTest.m`     | the `bayesModelSamples` dynamic container |
| `MvBayesTest.m`     | the `mvBayes` pipeline end-to-end (fit, predict, `mvSobol`) |
| `MvCVTest.m`        | the `mvCV` and `mvCVMF` cross-validation drivers |
| `MeanPredictorTest.m` | `meanPredictor` and `mvbMean` |
| `ElasticTest.m`     | `basisSetupElastic`, `mvBayesElastic`, elastic `mvCV` (skipped without fdasrvf) |

The `mvBayes`/`mvCV` tests use a lightweight mock model,
`tests/mocks/MockBayesModel.m`, so the full pipeline runs without an external
emulator (BASS/BPPR). Tests that need a toolbox (`pdist2`, `sobolset`, `spcol`)
are skipped automatically when it is absent.
