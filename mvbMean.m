classdef mvbMean
    %MVBMEAN Fast mean prediction of a fitted mvBayes, one input at a time.
    %
    %   M = FIT.MEANPREDICTOR(NDRAW) makes one from an mvBayes or mvBayesElastic
    %   fit. M.PREDICT(X) returns the response at the posterior mean of the basis
    %   coefficients, one row for each row of X, and M.COEFS(X) those coefficients.
    %   For an elastic basis the responses are functions on the original time
    %   scale, with the alignment undone. The result is a fixed function of X,
    %   so it can stand in for a simulator, for example in a calibration.
    %
    %   The means of the coefficients come from the models themselves. A model
    %   can offer a method
    %
    %       p = meanPredictor(model, models, idxSamples)
    %
    %   that returns an object whose predict(X) gives the posterior means of all
    %   the fits in the cell array MODELS at the rows of X, one column per fit, or
    %   [] if it cannot do that for these fits. IDXSAMPLES are the posterior
    %   samples to average over; a model that knows its mean without samples may
    %   ignore them. Models without the method, and those that return [], are
    %   asked for those samples with their ordinary predict, and the samples are
    %   averaged.
    %
    %   With basisType "jfpcah" and srvf false the step from the coefficients to
    %   the function is compiled (mvb_curve_mex.c, buildtool mex). Everything else,
    %   and that one without the compiled file, runs in MATLAB.
    %
    %   MVBMEAN(MODELS, BASIS, ARGS) builds one without a fit: MODELS has the
    %   method predict described above, or is a cell array of fits whose own predict is
    %   called with the trailing arguments ARGS, and BASIS is a struct with
    %     time, f, fmean, w, wmean   an elastic basis: basis components x time
    %                                points and the means, for the aligned functions
    %                                and the log-derivatives of the warps; or
    %     basis, center, scale       any other linear basis.
    %
    %   See also mvBayes, mvBayesElastic, basisSetupElastic

    properties (SetAccess = private)
        models      % object with predict(X), or cell array of fits
        args        % arguments of the fits' own predict
        basis       % struct, as above
    end

    properties (Access = private)
        Af          % [f; fmean] and [w; wmean], for the compiled code
        Aw
    end

    methods
        function obj = mvbMean(models, basis, args)
            if nargin < 3, args = {}; end
            obj.models = models;  obj.basis = basis;  obj.args = args;
            if isfield(basis, 'time')
                obj.Af = [basis.f; basis.fmean];  obj.Aw = [basis.w; basis.wmean];
            end
        end

        function m = coefs(obj, X)
            %COEFS Posterior mean of the basis coefficients, one row per row of X.
            if iscell(obj.models)
                m = zeros(size(X, 1), numel(obj.models));
                for k = 1:numel(obj.models), m(:, k) = mean(obj.models{k}.predict(X, obj.args{:}), 1); end
            else
                m = obj.models.predict(X);
            end
        end

        function Y = predict(obj, X)
            %PREDICT Response at the mean coefficients, one row per row of X.
            m = obj.coefs(X);
            if isempty(obj.Af)
                Y = obj.basis.center + (m * obj.basis.basis) .* obj.basis.scale;
                if isfield(obj.basis, 'map'), Y = obj.basis.map.toFunctions(Y); end
            elseif compiled()
                Y = mvb_curve_mex(m, obj.Af, obj.Aw, obj.basis.time);
            else
                m = [m, ones(size(m, 1), 1)];
                Y = basisSetupElastic.warpBack(m * obj.Af, m * obj.Aw, obj.basis.time);
            end
        end
    end

    methods (Static)
        function obj = fromFit(fit, nDraw, fast)
            %FROMFIT Called by the meanPredictor method of mvBayes.
            b = fit.basisInfo;
            if strcmpi(b.basisType, "pns")
                error('mvBayes:meanPredictor', 'meanPredictor works with linear bases, not with "pns".');
            end
            idx = round(linspace(1, fit.nSamples, min(nDraw, fit.nSamples)));  bm = fit.bmList;

            models = [];  args = {};
            if fast && isobject(bm{1}) && ismethod(bm{1}, 'meanPredictor') && all(cellfun(@(f) strcmp(class(f), class(bm{1})), bm))
                models = bm{1}.meanPredictor(bm, idx);
            end
            if isempty(models)
                models = bm;  args = mvbInternal.idxSamplesArgs(bm{1}, fit.idxSamplesArg, idx, fit.X);
                if isempty(args) && numel(idx) < fit.nSamples
                    warning('mvBayes:meanPredictor', ['''%s'' is not an argument of the bayesModel predict ' ...
                        'function, so the mean is over all samples. Name it in idxSamplesArg.'], fit.idxSamplesArg);
                end
            end

            if isa(b, 'basisSetupElastic') && b.basisType == "jfpcah" && ~b.srvf
                N = numel(b.time);
                basis = struct('time', b.time, 'f', b.basis(:, 1:N), 'fmean', b.Ycenter(1:N), ...
                    'w', b.basis(:, N+1:end) / b.C, 'wmean', b.Ycenter(N+1:end) / b.C);
            else
                basis = struct('basis', b.basis, 'center', b.Ycenter, 'scale', b.Yscale);
                if isa(b, 'basisSetupElastic'), basis.map = b; end
            end
            obj = mvbMean(models, basis, args);
        end
    end
end

function tf = compiled()
persistent there
if isempty(there), there = exist('mvb_curve_mex', 'file') == 3; end
tf = there;
end
