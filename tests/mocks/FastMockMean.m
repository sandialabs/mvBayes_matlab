classdef FastMockMean
    %FASTMOCKMEAN Posterior means of several FASTMOCKMODEL fits.
    properties
        beta
    end
    methods
        function obj = FastMockMean(beta), obj.beta = beta; end
        function m = predict(obj, X), m = [ones(size(X, 1), 1), X] * obj.beta; end
    end
end
