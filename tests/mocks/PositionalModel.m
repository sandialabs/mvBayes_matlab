classdef PositionalModel
    %POSITIONALMODEL Model whose predict takes the sample index only by
    %   position: predict(Xtest, 'idx', 3) is an error.

    properties
        samples
    end

    methods
        function obj = PositionalModel(X, y)
            b = [ones(size(X,1),1), X] \ y;
            obj.samples = struct('beta', b' + 0.01*(1:30)', 'residSD', ones(30,1));
        end

        function pred = predict(obj, Xtest, idx)
            arguments
                obj
                Xtest
                idx = 1:30
            end
            pred = obj.samples.beta(idx, :) * [ones(size(Xtest,1),1), Xtest]';
        end
    end
end
