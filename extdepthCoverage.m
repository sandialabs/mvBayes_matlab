function out = extdepthCoverage(obs, ensemble, alpha)
%EXTDEPTHCOVERAGE Coverage of simultaneous extremal-depth central regions.
%
%   out = extdepthCoverage(obs, ensemble, alpha)
%
%   obs      : [N,T]   observed curves
%   ensemble : [M,N,T] ensemble of curves
%   alpha    : proportion of the ensemble to exclude, in [0,1) (default 0.05)
%
%   For each case, the central region is the pointwise envelope of the ensemble
%   curves whose extremal depth exceeds alpha. A case is covered if its
%   observed curve lies inside the region everywhere.
%
%   out is a struct with fields
%     coverageTarget : 1 - alpha
%     coverage       : proportion of cases covered
%     intervalWidths : [N,1] mean width of each region
%     lower, upper   : [N,T] region bounds
%
%   See also extremalDepth

arguments
    obs {mustBeNumeric}
    ensemble {mustBeNumeric}
    alpha (1,1) double {mustBeGreaterThanOrEqual(alpha,0), mustBeLessThan(alpha,1)} = 0.05
end

[M, N, T] = size(ensemble);
if ~isequal(size(obs), [N, T])
    error('extdepthCoverage:badSize', ...
        'obs must be N x T, where ensemble is M x N x T.');
end

lower = zeros(N, T);
upper = zeros(N, T);
for i = 1:N
    curves = reshape(ensemble(:, i, :), [M, T]);
    % The deepest curve has depth 1 > alpha, so some curve is always retained
    curves = curves(extremalDepth(curves) > alpha, :);
    lower(i, :) = min(curves, [], 1);
    upper(i, :) = max(curves, [], 1);
end

out.coverageTarget = 1 - alpha;
out.coverage       = mean(all(obs >= lower & obs <= upper, 2));
out.intervalWidths = mean(upper - lower, 2);
out.lower          = lower;
out.upper          = upper;
end
