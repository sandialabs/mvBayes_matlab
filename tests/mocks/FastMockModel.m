classdef FastMockModel < MockBayesModel
    %FASTMOCKMODEL MockBayesModel with a meanPredictor method, see mvbMean.
    %   Models with two inputs refuse, to test the way back to predict.

    methods
        function obj = FastMockModel(X, y, nSamples)
            obj@MockBayesModel(X, y, nSamples);
        end

        function m = meanPredictor(~, models, idxSamples)
            m = [];
            if numel(models{1}.beta0) == 3, return, end
            beta = cellfun(@(f) mean(f.samples.beta(idxSamples, :), 1)', models, 'UniformOutput', false);
            m = FastMockMean([beta{:}]);
        end
    end
end
