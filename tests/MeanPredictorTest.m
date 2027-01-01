classdef MeanPredictorTest < matlab.unittest.TestCase
    %MEANPREDICTORTEST Tests for meanPredictor and mvbMean.
    %
    %   The elastic tests are skipped unless fdasrvf_MATLAB is on the path.

    properties
        X
        Y
        x
    end

    properties (TestParameter)
        model = {@(X, y) MockBayesModel(X, y, 30), @(X, y) FastMockModel(X, y, 30)}
        nInput = {2, 3}
        kind = {{"jfpcah", false}, {"jfpcah", true}, {"jfpca", false}}
    end

    methods (TestClassSetup)
        function buildData(testCase)
            here = fileparts(mfilename('fullpath'));
            testCase.applyFixture(matlab.unittest.fixtures.PathFixture(fileparts(here)));
            testCase.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(here, 'mocks')));
            rng(1);
            tt = linspace(0, 1, 60);
            testCase.X = rand(30, 3);  testCase.x = rand(5, 3);
            testCase.Y = (1 + testCase.X(:,2)) .* exp(-(tt - 0.35 - 0.3*testCase.X(:,1)).^2 / (2*0.09^2));
        end
    end

    methods (Test)
        function linearBasis(testCase, model, nInput)
            j = 1:nInput;
            [~, fit] = evalc('mvBayes(model, testCase.X(:, j), testCase.Y, ''nBasis'', 4, ''scale'', true)');
            use = round(linspace(1, 30, 7));
            P = fit.predict(testCase.x(:, j), 'idxSamples', use);
            m = fit.meanPredictor(7);
            testCase.verifyEqual(m.predict(testCase.x(:, j)), reshape(mean(P, 1), 5, 60), 'AbsTol', 1e-12);
            testCase.verifyEqual(iscell(m.models), ~(isa(fit.bmList{1}, 'FastMockModel') && nInput == 3));
            testCase.verifyEqual(fit.meanPredictor(7, fast=false).predict(testCase.x(:, j)), m.predict(testCase.x(:, j)), 'AbsTol', 1e-12);
        end

        function elasticBasis(testCase, kind, model)
            testCase.assumeTrue(exist('fdawarp', 'class') > 0, 'fdasrvf_MATLAB not available.');
            w = fdawarp(testCase.Y', linspace(2, 9, 60)'); %#ok<NASGU>
            [~, w] = evalc('w.time_warping()'); %#ok<ASGLU>
            [~, fit] = evalc('mvBayesElastic(model, testCase.X, testCase.Y, ''warpData'', w, ''nBasis'', 4, ''basisType'', kind{1}, ''srvf'', kind{2})');
            P = fit.predict(testCase.x);
            want = fit.basisInfo.toFunctions(reshape(mean(P, 1), 5, []));
            m = fit.meanPredictor(30);
            testCase.verifyEqual(m.predict(testCase.x), want, 'AbsTol', 1e-10);
            f = [tempname '.mat'];  save(f, 'm');  c = onCleanup(@() delete(f));
            testCase.verifyEqual(load(f).m.predict(testCase.x(2, :)), want(2, :), 'AbsTol', 1e-10);
        end

        function compiledCurve(testCase)   % made-up bases, with warps so steep that their slopes are limited
            testCase.assumeEqual(exist('mvb_curve_mex', 'file'), 3, 'mvb_curve_mex is not compiled.');
            rng(4);
            for steep = [1 8 40]
                t = linspace(-1, 3, 80);  M = randn(6, 3);
                b = struct('time', t, 'f', randn(3, 80), 'fmean', randn(1, 80), 'w', steep * randn(3, 80) / 3, 'wmean', randn(1, 80));
                got = mvbMean(FastMockMean([zeros(1, 3); eye(3)]), b).predict(M);
                want = basisSetupElastic.warpBack(M * b.f + b.fmean, M * b.w + b.wmean, t);
                testCase.verifyEqual(got, want, 'AbsTol', 1e-6);   % almost vertical pieces magnify rounding
            end
        end

        function noSampleArgument(testCase)
            [~, fit] = evalc('mvBayes(@(X, y) MockBayesModel(X, y, 30), testCase.X, testCase.Y, ''nBasis'', 2, ''idxSamplesArg'', ''other'')');
            testCase.verifyWarning(@() fit.meanPredictor(5), 'mvBayes:meanPredictor');
        end
    end
end
