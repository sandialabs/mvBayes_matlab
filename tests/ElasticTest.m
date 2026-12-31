classdef ElasticTest < matlab.unittest.TestCase
    %ELASTICTEST Tests for basisSetupElastic, mvBayesElastic and elastic mvCV.
    %
    %   Skipped unless fdasrvf_MATLAB is on the path.
    %
    %   Run with:  results = runtests('tests')      (or the "test" build task)

    properties
        X
        Y
        warpData
        model = @(X, y) MockBayesModel(X, y, 10)
    end

    properties (TestParameter)
        basisType = {"jfpca", "jfpcah"}
        srvf = {false, true}
    end

    methods (TestClassSetup)
        function addPaths(testCase)
            here = fileparts(mfilename('fullpath'));
            testCase.applyFixture( ...
                matlab.unittest.fixtures.PathFixture(fileparts(here)));
            testCase.applyFixture( ...
                matlab.unittest.fixtures.PathFixture(fullfile(here, 'mocks')));
            testCase.assumeTrue(exist('fdawarp', 'class') > 0, ...
                'fdasrvf_MATLAB not available.');
        end

        function buildData(testCase)
            % Bumps whose height and location depend on the inputs
            rng(1);
            n = 30; M = 60;
            tt = linspace(0, 1, M);
            testCase.X = rand(n, 2);
            testCase.Y = (1 + testCase.X(:,2)) .* ...
                exp(-(tt - 0.35 - 0.3*testCase.X(:,1)).^2 / (2*0.09^2));
            testCase.warpData = align(testCase.Y, tt);
        end
    end

    methods
        function e = relErr(testCase, Yhat)
            Y0 = testCase.Y;
            e = sqrt(mean((Yhat - Y0).^2, 'all') / mean((Y0 - mean(Y0,1)).^2, 'all'));
        end
    end

    methods (Test)

        function jointVectorsMapBackToOriginalFunctions(testCase, basisType, srvf)
            b = basisSetupElastic(testCase.Y, testCase.warpData, basisType, nan, 0.99, srvf);
            testCase.verifyLessThan(testCase.relErr(b.toFunctions(b.Y)), 0.03);
        end

        function basisIsConsistent(testCase, basisType, srvf)
            b = basisSetupElastic(testCase.Y, testCase.warpData, basisType, 4, 0.99, srvf);
            testCase.verifySize(b.basis, [4, 2*60 + srvf]);
            testCase.verifyEqual(b.basis*b.basis', eye(4), 'AbsTol', 1e-10);
            testCase.verifyEqual((b.Y - b.Ycenter)*b.basis', b.coefs, 'AbsTol', 1e-8);
            testCase.verifyEqual(b.getYtrunc() + b.truncError, b.Y, 'AbsTol', 1e-10);
        end

        function propVarExplainedIsReached(testCase, basisType)
            b = basisSetupElastic(testCase.Y, testCase.warpData, basisType, nan, 0.99);
            testCase.verifyGreaterThanOrEqual(b.propVarExplained, 0.99);
        end

        function weightIsNearOptimalForTruncation(testCase, basisType)
            nBasis = 4;
            err = @(C) testCase.relErr(truncated(basisSetupElastic( ...
                testCase.Y, testCase.warpData, basisType, nBasis, 0.99, false, C)));
            best = err(nan);
            for C = [0.1, 1, 3, 10, 100, 4000]
                testCase.verifyLessThanOrEqual(best, 1.05*err(C), sprintf('C = %g', C));
            end
        end

        function weightIgnoresVerticalShift(testCase)
            b = basisSetupElastic(testCase.Y, testCase.warpData, "jfpcah", 4);
            for shift = [-1000, 1000]
                w = testCase.warpData;
                w.f = w.f + shift;
                w.fn = w.fn + shift;
                bShift = basisSetupElastic(testCase.Y + shift, w, "jfpcah", 4);
                testCase.verifyEqual(bShift.C, b.C, 'RelTol', 1e-3);
            end
        end

        function timeNeedNotBeUnitInterval(testCase, srvf)
            w = align(testCase.Y, linspace(5, 25, 60));
            b = basisSetupElastic(testCase.Y, w, "jfpcah", nan, 0.99, srvf);
            testCase.verifyLessThan(testCase.relErr(b.toFunctions(b.Y)), 0.03);
        end

        function alignedDataNeedNoWeight(testCase)
            w = testCase.warpData;
            w.f = w.fn;
            w.gam = repmat(linspace(0,1,60)', 1, 30);
            b = basisSetupElastic(w.fn', w, "jfpca");
            testCase.verifyEqual(b.C, 1);
            testCase.verifyEqual(b.toFunctions(b.Y), w.fn', 'AbsTol', 1e-6);
        end

        function newFunctionsCanBeProjected(testCase, basisType, srvf)
            b = basisSetupElastic(testCase.Y, testCase.warpData, basisType, 6, 0.99, srvf);
            Ynew = testCase.Y(1:5, :);
            testCase.verifySize(b.getCoefs(Ynew), [5, 6]);
            rebuilt = b.toFunctions(b.preprocessY(Ynew));
            testCase.verifyEqual(rebuilt, Ynew, 'AbsTol', 0.1);
        end

        function modelPredictsOriginalFunctions(testCase, basisType)
            fit = mvBayesElastic(testCase.model, testCase.X, testCase.Y, ...
                'warpData', testCase.warpData, 'basisType', basisType);
            pred = fit.predict(testCase.X);
            testCase.verifySize(pred, [10, 30, 120]);
            Yhat = fit.basisInfo.toFunctions(reshape(mean(pred, 1), 30, 120));
            testCase.verifyLessThan(testCase.relErr(Yhat), 0.3);
        end

        function sobolIndicesAreForOriginalFunctions(testCase, basisType, srvf)
            testCase.assumeTrue(exist('sobolset', 'file') > 0, 'sobolset not available.');
            fit = mvBayesElastic(testCase.model, testCase.X, testCase.Y, 'srvf', srvf, ...
                'warpData', testCase.warpData, 'basisType', basisType);
            fit = fit.mvSobol(true, 512);
            testCase.verifySize(fit.firstOrderSobol, [1, 2, 60]);
            testCase.verifySize(fit.totalOrderSobol, [1, 2, 60]);

            % Compare with the variance of the functions that were simulated
            U = rand(5000, 2);
            lo = min(testCase.X); hi = max(testCase.X);
            U = lo + U .* (hi - lo);
            tt = linspace(0, 1, 60);
            Yref = (1 + U(:,2)) .* exp(-(tt - 0.35 - 0.3*U(:,1)).^2 / (2*0.09^2));
            testCase.verifyGreaterThan(corr(fit.varTotal(:), var(Yref)'), 0.95);
        end

        function crossValidationRuns(testCase, basisType)
            testCase.assumeTrue(exist('pdist2', 'file') > 0, 'pdist2 not available.');
            out = mvCV(testCase.model, testCase.X, testCase.Y, 'kFolds', 3, 'seed', 1, ...
                'warpData', testCase.warpData, 'basisType', basisType);
            testCase.verifySize(out.rmse, [3 1]);
            testCase.verifyGreaterThan(out.rSquared, 0.7);
        end

        function badInputsAreRejected(testCase)
            testCase.verifyError(@() basisSetupElastic(testCase.Y, testCase.warpData, "pca"), ...
                'basisSetupElastic:badBasisType');
            testCase.verifyError(@() basisSetupElastic(testCase.Y(1:5,:), testCase.warpData), ...
                'basisSetupElastic:badWarpData');
            testCase.verifyError(@() basisSetupElastic(testCase.Y, ...
                fdawarp(testCase.Y', linspace(0,1,60)')), 'basisSetupElastic:notAligned');
        end
    end
end

% =========================================================================
function w = align(Y, tt)
w = fdawarp(Y', tt');
[~, w] = evalc('w.time_warping()');
end

function Y = truncated(b)
Y = b.toFunctions(b.getYtrunc());
end
