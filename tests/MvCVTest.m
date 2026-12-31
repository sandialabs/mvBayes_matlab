classdef MvCVTest < matlab.unittest.TestCase
    %MVCVTEST Tests for the mvCV cross-validation driver using a mock model.
    %
    %   Run with:  results = runtests('tests')      (or the "test" build task)

    properties
        X
        Y
        model
        nBasis = 3
    end

    methods (TestClassSetup)
        function addPaths(testCase)
            here = fileparts(mfilename('fullpath'));
            testCase.applyFixture( ...
                matlab.unittest.fixtures.PathFixture(fileparts(here)));
            testCase.applyFixture( ...
                matlab.unittest.fixtures.PathFixture(fullfile(here, 'mocks')));
        end

        function buildData(testCase)
            rng(11);
            n = 50; p = 3; q = 10;
            X = rand(n, p);
            W = randn(p, testCase.nBasis);
            basis = orthogonalize(randn(testCase.nBasis, q));
            testCase.X = X;
            testCase.Y = (X * W) * basis;
            testCase.model = @(Xin, yin) MockBayesModel(Xin, yin, 30);
        end
    end

    methods
        function out = runCV(testCase, varargin)
            % mvCV computes an energy score, which uses pdist2 from the
            % Statistics and Machine Learning Toolbox.
            testCase.assumeTrue(exist('pdist2', 'file') > 0, ...
                'Statistics and Machine Learning Toolbox (pdist2) not available.');
            out = mvCV(testCase.model, testCase.X, testCase.Y, ...
                'nBasis', testCase.nBasis, ...
                'residSDExtract', @(m) m.samples.residSD, ...
                varargin{:});
        end
    end

    methods (Test)

        function returnsAllDocumentedFields(testCase)
            nRep = 3;
            out = testCase.runCV('nRep', nRep, 'nTrain', 30, 'nTest', 15, 'seed', 1);
            fields = {'rmse','rSquared','coverageTarget','coverage', ...
                'energyScore','crps','intervalWidth','intervalScore', ...
                'fitTime','predictTime','effectiveArgs'};
            for i = 1:numel(fields)
                testCase.verifyTrue(isfield(out, fields{i}), ...
                    sprintf('missing field %s', fields{i}));
            end
            % Per-rep vectors are nRep x 1 and finite.
            for f = {'rmse','rSquared','coverage','energyScore','crps','intervalWidth', ...
                    'intervalScore','fitTime','predictTime'}
                testCase.verifySize(out.(f{1}), [nRep 1], ...
                    sprintf('size of %s', f{1}));
            end
            testCase.verifyTrue(all(isfinite(out.rmse)));
            testCase.verifyTrue(all(isfinite(out.crps) & out.crps > 0));
            % effectiveArgs echoes the resolved split.
            testCase.verifyEqual(out.effectiveArgs.nTrain, 30);
            testCase.verifyEqual(out.effectiveArgs.nTest, 15);
            testCase.verifyEqual(out.effectiveArgs.nRep, nRep);
        end

        function seedMakesRunReproducible(testCase)
            out1 = testCase.runCV('nRep', 2, 'nTrain', 30, 'nTest', 15, 'seed', 42);
            out2 = testCase.runCV('nRep', 2, 'nTrain', 30, 'nTest', 15, 'seed', 42);
            testCase.verifyEqual(out1.rmse, out2.rmse, 'AbsTol', 1e-10);
            testCase.verifyEqual(out1.rSquared, out2.rSquared, 'AbsTol', 1e-10);
        end

        function goodPredictionGivesHighRSquared(testCase)
            % Noise-free linear response -> CV R^2 should be high.
            out = testCase.runCV('nRep', 1, 'nTrain', 35, 'nTest', 15, 'seed', 3);
            testCase.verifyGreaterThan(out.rSquared, 0.9);
        end

        function empiricalUqTruncMethodRuns(testCase)
            out = testCase.runCV('nRep', 1, 'nTrain', 30, 'nTest', 15, ...
                'seed', 5, 'uqTruncMethod', "empirical");
            testCase.verifyEqual(out.effectiveArgs.uqTruncMethod, "empirical");
            testCase.verifyTrue(isfinite(out.coverage));
        end

        function gaussianUqTruncMethodRuns(testCase)
            out = testCase.runCV('nRep', 1, 'nTrain', 30, 'nTest', 15, ...
                'seed', 5, 'uqTruncMethod', "gaussian");
            testCase.verifyEqual(out.effectiveArgs.uqTruncMethod, "gaussian");
        end

        function extdepthIntervalRuns(testCase)
            out = testCase.runCV('nRep', 2, 'nTrain', 30, 'nTest', 15, ...
                'seed', 5, 'nBasis', 2, 'intervalType', "extdepth");
            testCase.verifyEqual(out.effectiveArgs.intervalType, "extdepth");
            testCase.verifyTrue(all(out.coverage >= 0 & out.coverage <= 1));
            testCase.verifyTrue(all(out.intervalWidth > 0));
            testCase.verifyTrue(all(isfinite(out.intervalScore)));
        end

        function multiFidelityCVRuns(testCase)
            testCase.assumeTrue(exist('pdist2', 'file') > 0, ...
                'Statistics and Machine Learning Toolbox (pdist2) not available.');
            for type = ["euclidean", "extdepth"]
                out = mvCVMF(testCase.model, testCase.X, testCase.X, ...
                    testCase.Y, 0.9*testCase.Y, 'nTrain', 30, 'nTest', 15, ...
                    'seed', 5, 'intervalType', type);
                testCase.verifyTrue(isfinite(out.crps));
                testCase.verifyTrue(isfinite(out.coverage));
            end
        end

        function multiFidelityResidErrorUsesBothModels(testCase)
            testCase.assumeTrue(exist('pdist2', 'file') > 0, ...
                'Statistics and Machine Learning Toolbox (pdist2) not available.');
            % Unit residual SD in both models dominates all other error, so
            % each of the K coefficients has error variance 2.
            model = @(Xin, yin) MockBayesModel(Xin, yin, 1000);
            Z = 0.9*testCase.Y;
            out = mvCVMF(model, testCase.X, testCase.X, testCase.Y, Z, ...
                'nTrain', 30, 'nTest', 15, 'seed', 5, ...
                'residSDExtract', @(m) ones(1000, 1));
            K = basisSetupMF(testCase.Y, Z).nBasis;
            expected = sqrt(2 * chi2inv(0.95, K) / size(testCase.Y, 2));
            testCase.verifyEqual(out.intervalWidth, expected, 'RelTol', 0.1);
        end

        % ------------------------------------------------------- error paths ----
        function badOptionNonStringName(testCase)
            testCase.verifyError( ...
                @() mvCV(testCase.model, testCase.X, testCase.Y, 5, 10), ...
                'mvCV:badOption');
        end

        function badOptionMissingValue(testCase)
            testCase.verifyError( ...
                @() mvCV(testCase.model, testCase.X, testCase.Y, 'nRep'), ...
                'mvCV:badOption');
        end

        function badSplitNTrainTooLarge(testCase)
            n = size(testCase.X, 1);
            testCase.verifyError( ...
                @() mvCV(testCase.model, testCase.X, testCase.Y, 'nTrain', n), ...
                'mvCV:badSplit');
        end

        function badSplitNTestTooLarge(testCase)
            n = size(testCase.X, 1);
            testCase.verifyError( ...
                @() mvCV(testCase.model, testCase.X, testCase.Y, 'nTest', n), ...
                'mvCV:badSplit');
        end

        function badSplitSumTooLarge(testCase)
            n = size(testCase.X, 1);
            testCase.verifyError( ...
                @() mvCV(testCase.model, testCase.X, testCase.Y, ...
                    'nTrain', n-2, 'nTest', 5), ...
                'mvCV:badSplit');
        end

        function kFoldsCoversEveryObservationOnce(testCase)
            k = 5;
            out = testCase.runCV('kFolds', k, 'seed', 1);
            testCase.verifyEqual(out.effectiveArgs.nRep, k);
            testCase.verifySize(out.rmse, [k 1]);
            n = size(testCase.X, 1);
            testCase.verifyEqual(sum(out.effectiveArgs.nTest), n);
            testCase.verifyEqual(out.effectiveArgs.nTrain, n - out.effectiveArgs.nTest);
        end

        function badKFolds(testCase)
            testCase.verifyError( ...
                @() mvCV(testCase.model, testCase.X, testCase.Y, 'kFolds', 1), ...
                'mvCV:badSplit');
        end

        function residErrorUsesYscale(testCase)
            % With scale=true, interval width must track the response scale.
            % Noise keeps the error above rounding level.
            rng(12);
            Yn = testCase.Y + 0.1*randn(size(testCase.Y));
            args = {'nBasis', testCase.nBasis, ...
                'residSDExtract', @(m) m.samples.residSD, ...
                'nTrain', 30, 'nTest', 15, 'seed', 2, 'scale', true};
            c = 1000;
            outA = mvCV(testCase.model, testCase.X, Yn, args{:});
            out = mvCV(testCase.model, testCase.X, c * Yn, args{:});
            testCase.verifyEqual(out.rmse, c * outA.rmse, 'RelTol', 0.2);
        end

        function badIntervalType(testCase)
            testCase.verifyError( ...
                @() mvCV(testCase.model, testCase.X, testCase.Y, ...
                    'intervalType', "notatype"), ...
                'mvCV:badIntervalType');
        end

        function badUqTruncMethod(testCase)
            % Validated up front, before any model is fit.
            testCase.verifyError( ...
                @() testCase.runCV('nRep', 1, 'nTrain', 30, 'nTest', 15, ...
                    'seed', 1, 'uqTruncMethod', "notamethod"), ...
                'mvCV:badUqTruncMethod');
        end

    end
end
