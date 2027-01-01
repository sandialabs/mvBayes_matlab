classdef basisSetupElastic < basisSetup
    % Joint amplitude/phase (elastic) functional PCA basis. Used in
    % mvBayesElastic. Requires fdasrvf_MATLAB.
    %
    % Each response is represented by its aligned function and its warping
    % function, stacked into one vector g = [f, C*w], and PCA is applied to g:
    %
    %   f : the aligned function or, if srvf is true, its SRVF with the
    %       signed square root of the function value at index id appended.
    %   w : a linearized warping function: the log-derivative transform
    %       ("jfpcah"), or the shooting vector from the Karcher mean of the
    %       square-root slopes ("jfpca").
    %   C : weight of phase relative to amplitude. Without truncation the
    %       reconstruction does not depend on C, so C is chosen to minimize
    %       the error, in the original function space, of the reconstruction
    %       from a truncated basis.
    %
    % Y, Ycenter, basis, coefs and truncError all refer to g. Use toFunctions
    % to map g back to functions on the original (unaligned) time scale.

    properties
        warpData    % fdawarp object the basis was computed from
        srvf        % whether amplitude is represented by the SRVF
        C           % weight of phase relative to amplitude
        id          % index at which the function value is kept (srvf only)
        time        % time points, 1 x M
        muPsi       % base point of the shooting vectors ("jfpca" only)
    end

    methods
        function obj = basisSetupElastic(Y, warpData, basisType, nBasis, propVarExplained, srvf, C)
            %BASISSETUPELASTIC Compute an elastic basis for the responses Y.
            %
            %   Y                : n x M matrix of functions.
            %   warpData         : fdawarp object that has aligned Y'. If
            %                      empty, Y is aligned with default settings.
            %   basisType        : "jfpcah" (default) or "jfpca".
            %   nBasis           : number of components; NaN selects it from
            %                      propVarExplained.
            %   propVarExplained : proportion of variance of g to explain
            %                      when choosing nBasis (default 0.99).
            %   srvf             : represent amplitude by the SRVF
            %                      (default false).
            %   C                : phase weight; NaN (default) chooses it.
            arguments
                Y {mustBeNumeric}
                warpData = []
                basisType = "jfpcah"
                nBasis = nan
                propVarExplained = 0.99
                srvf (1,1) logical = false
                C (1,1) double = nan
            end

            basisType = lower(string(basisType));
            if ~any(basisType == ["jfpca", "jfpcah"])
                error('basisSetupElastic:badBasisType', ...
                    'basisType must be "jfpca" or "jfpcah".');
            end
            if isempty(which('fdawarp'))
                error('basisSetupElastic:fdasrvfRequired', ...
                    'Elastic bases require fdasrvf_MATLAB on the path.');
            end

            if isempty(warpData)
                fprintf('warpData not provided. Aligning Y with default settings.\n');
                warpData = fdawarp(Y', linspace(0, 1, size(Y,2))');
                warpData = warpData.time_warping();
            end
            if isempty(warpData.fn) || isempty(warpData.gam)
                error('basisSetupElastic:notAligned', ...
                    'warpData must be aligned, e.g. by time_warping.');
            end
            if ~isequal(size(warpData.fn), size(Y'))
                error('basisSetupElastic:badWarpData', ...
                    'warpData must hold the same functions as Y, one per column.');
            end

            % Map between functions and joint vectors
            map.basisType = basisType;
            map.srvf = srvf;
            map.time = warpData.time(:)';
            map.id = round(numel(map.time) / 2);
            map.muPsi = [];
            if basisType == "jfpca"
                map.muPsi = reshape(SqrtMean(warpData.gam), 1, []);
            end

            [F, W] = toBlocks(map, warpData.fn, warpData.qn, warpData.gam);
            if isnan(C)
                C = chooseC(map, F, W, warpData.f', nBasis, propVarExplained);
            elseif C <= 0
                error('basisSetupElastic:badC', 'C must be positive.');
            end

            obj@basisSetup([F, C*W], "pca", [], nBasis, propVarExplained, true, false);
            obj.basisType = basisType;
            obj.warpData = warpData;
            obj.srvf = srvf;
            obj.C = C;
            obj.id = map.id;
            obj.time = map.time;
            obj.muPsi = map.muPsi;
        end

        function Yjoint = toJoint(obj, fn, qn, gam)
            %TOJOINT Joint vectors (n x nMV) of functions already aligned.
            %
            %   fn, qn, gam : M x n aligned functions, their SRVFs, and the
            %                 warping functions, as stored in fdawarp.
            [F, W] = toBlocks(obj, fn, qn, gam);
            Yjoint = [F, obj.C*W];
        end

        function Yfun = toFunctions(obj, Yjoint)
            %TOFUNCTIONS Map joint vectors (n x nMV) to functions (n x M) on
            %   the original time scale, i.e. undo the alignment.
            nF = numel(obj.time) + obj.srvf;
            Yfun = fromBlocks(obj, Yjoint(:, 1:nF), Yjoint(:, nF+1:end) / obj.C);
        end

        function Yjoint = preprocessY(obj, Ytest)
            %PREPROCESSY Align Ytest (n x M functions) to the training
            %   template and return joint vectors. Returns obj.Y if unset.
            arguments
                obj
                Ytest = []
            end
            if isempty(Ytest)
                Yjoint = obj.Y;
            else
                [fn, qn, gam] = obj.warpData.align_new(Ytest');
                Yjoint = obj.toJoint(fn, qn, gam);
            end
        end

        function coefs = getCoefs(obj, Ytest)
            %GETCOEFS Coefficients of Ytest (n x M functions), after aligning
            %   it to the training template. Pass [] to return obj.coefs.
            arguments
                obj
                Ytest = []
            end
            if isempty(Ytest)
                coefs = obj.coefs;
            else
                coefs = (obj.preprocessY(Ytest) - obj.Ycenter) * obj.basis';
            end
        end
    end

    methods (Static)
        function Y = warpBack(F, W, time)
            %WARPBACK Functions on the original time scale from aligned
            %   functions F and log-derivatives W of their warping functions,
            %   by row. This is toFunctions for "jfpcah" without srvf.
            Y = undoWarp(F, exp(W - max(W, [], 2)), time);
        end
    end
end

% =========================================================================
% In the functions below, map is either the struct built in the constructor
% or the finished object; both have basisType, srvf, time, id and muPsi.

function [F, W] = toBlocks(map, fn, qn, gam)
%TOBLOCKS Amplitude (F) and unweighted phase (W) representations, by row.
if map.srvf
    f0 = fn(map.id, :);
    F = [qn; sign(f0) .* sqrt(abs(f0))]';
else
    F = fn';
end

if map.basisType == "jfpcah"
    W = gam_to_h(gam)';
else
    [M, n] = size(gam);
    W = zeros(n, M);
    for i = 1:n
        psi = sqrt(max(gradient(gam(:,i), 1/(M-1)), 0));
        W(i,:) = inv_exp_map(map.muPsi, psi);
    end
end
end

% =========================================================================
function Y = fromBlocks(map, F, W)
%FROMBLOCKS Inverse of toBlocks, followed by undoing the alignment.
t = map.time;
M = numel(t);

if map.srvf
    q = F(:, 1:M);
    f0 = F(:, M+1);
    fn = cumtrapz(t, q .* abs(q), 2);
    fn = fn - fn(:, map.id) + sign(f0) .* f0.^2;
else
    fn = F;
end

if map.basisType == "jfpcah"
    slope = exp(W - max(W, [], 2));
else
    % Exponential map at the same base point used by toBlocks
    vNorm = sqrt(trapz(linspace(0, 1, M), W.^2, 2));
    slope = (cos(vNorm) .* map.muPsi + sin(vNorm) ./ max(vNorm, eps) .* W).^2;
end
Y = undoWarp(fn, slope, t);
end

function Y = undoWarp(fn, slope, t)
%UNDOWARP Functions whose aligned versions are fn, from the slopes of their
%   warping functions up to a constant.
% Keep the warping functions strictly increasing, so they can be inverted
slope = max(slope, 1e-8 * max(slope, [], 2));
gam = cumtrapz(slope, 2);
gam = gam ./ gam(:, end);

% fn(s) = f(gam(s)), so f is fn interpolated from the points gam(s)
Y = zeros(size(fn));
for i = 1:size(fn, 1)
    x = t(1) + (t(end) - t(1)) * gam(i,:);
    x(end) = t(end);
    Y(i,:) = interp1(x, fn(i,:), t);
end
end

% =========================================================================
function C = chooseC(map, F, W, Y, nBasis, propVarExplained)
%CHOOSEC Phase weight minimizing the truncated reconstruction error of Y.
Fc = F - mean(F, 1);
Wc = W - mean(W, 1);
varW = sum(Wc.^2, 'all');
if varW <= eps * numel(W)
    C = 1;      % no phase variability, so the weight is irrelevant
    return
end

% Start from the weight giving amplitude and phase equal total variance
C0 = sqrt(sum(Fc.^2, 'all') / varW);
if C0 == 0
    C = 1;
    return
end

if isnan(nBasis)
    sv = svd([Fc, C0*Wc], 'econ');
    nBasis = find(cumsum(sv.^2) >= propVarExplained * sum(sv.^2), 1);
    if isempty(nBasis)
        nBasis = numel(sv);
    end
end

% The error can have several local minima: scan, then refine the best
logC = log(C0) + linspace(-log(10), log(10), 9);
err = arrayfun(@truncErr, logC);
[errBest, j] = min(err);
[x, errRefined] = fminbnd(@truncErr, logC(max(j-1,1)), logC(min(j+1,end)), ...
    optimset('TolX', 0.02, 'Display', 'off'));
if errRefined > errBest
    x = logC(j);
end
C = exp(x);

    function err = truncErr(logC)
        Cx = exp(logC);
        [U, S, V] = svd([Fc, Cx*Wc], 'econ');
        k = 1:min(nBasis, size(S,1));
        g = U(:,k) * S(k,k) * V(:,k)';
        nF = size(F, 2);
        Yhat = fromBlocks(map, g(:,1:nF) + mean(F,1), g(:,nF+1:end)/Cx + mean(W,1));
        err = mean((Yhat - Y).^2, 'all');
    end
end
