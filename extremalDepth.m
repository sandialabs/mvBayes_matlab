function depth = extremalDepth(x)
%EXTREMALDEPTH Extremal depth of each curve in a sample of curves.
%
%   depth = extremalDepth(x)
%
%   x     : [M,T] matrix holding one curve per row
%   depth : [M,1] extremal depth of each curve with respect to all rows of x
%
%   Curves are ordered by their pointwise depths, from the lowest depth up; a
%   curve's extremal depth is the proportion of curves that are at most as
%   deep. Tied curves have equal depth.
%
%   Reference: Narisetty and Nair (2016), "Extremal Depth for Functional Data
%   and Applications", JASA.

if any(isnan(x), 'all')
    error('extremalDepth:missingValues', ...
        'Extremal depth cannot be computed with missing values.');
end

M = size(x, 1);
if M == 1
    depth = 1;      % tiedrank would rank along the row
    return
end

% Pointwise depth, up to scaling: -|#below - #above|. With mid-ranks r,
% #below - #above = 2r - M - 1.
pointwise = -abs(2*tiedrank(x) - M - 1);

% Comparing depth distributions from the lowest level up is the same as
% comparing the sorted pointwise depths lexicographically, which is the order
% unique returns the rows in.
[~, ~, group] = unique(sort(pointwise, 2), 'rows');
nAtMost = cumsum(accumarray(group, 1));
depth = nAtMost(group) / M;
end
