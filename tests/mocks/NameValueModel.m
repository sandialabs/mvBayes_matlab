classdef NameValueModel
    %NAMEVALUEMODEL Model whose predict takes the sample index only by name.

    properties
        samples
    end

    methods
        function obj = NameValueModel(X, y)
            b = [ones(size(X,1),1), X] \ y;
            obj.samples = struct('beta', b' + 0.01*(1:30)', 'residSD', ones(30,1));
        end

        function pred = predict(obj, Xtest, options)
            arguments
                obj
                Xtest
                options.idx = 1:30
            end
            pred = obj.samples.beta(options.idx, :) * [ones(size(Xtest,1),1), Xtest]';
        end
    end
end
