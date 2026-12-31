classdef mvBayesElastic < mvBayes
    %MVBAYESELASTIC mvBayes for functional responses with a joint
    %   amplitude/phase (elastic) functional PCA basis.
    %
    %   fit = mvBayesElastic(bayesModel, X, Y, 'Name', Value, ...)
    %
    %   Name-value options:
    %     'warpData'          fdawarp object that has aligned Y'. If empty
    %                         (default), Y is aligned with default settings.
    %     'basisType'         "jfpcah" (default) or "jfpca".
    %     'nBasis'            Number of components (default: chosen from
    %                         propVarExplained).
    %     'propVarExplained'  Proportion of variance to explain (default 0.99).
    %     'srvf'              Represent amplitude by the SRVF (default false).
    %     'nCores', 'residSDExtract', 'samplesExtract', 'idxSamplesArg'
    %                         As in mvBayes.
    %
    %   predict returns joint [aligned function, C*warping] vectors. Use
    %   fit.basisInfo.toFunctions to map an nObs x nMV matrix of them to
    %   functions on the original time scale. Sobol' indices are computed for
    %   those functions, not for the joint vectors.
    %
    %   See also basisSetupElastic, mvBayes

    methods
        function obj = mvBayesElastic(bayesModel, X, Y, options)
            arguments
                bayesModel
                X
                Y
                options.warpData = []
                options.basisType = "jfpcah"
                options.nBasis = nan
                options.propVarExplained = 0.99
                options.srvf = false
                options.nCores = 1
                options.residSDExtract = []
                options.samplesExtract = []
                options.idxSamplesArg = "idxSamples"
            end

            basisInfo = basisSetupElastic(Y, options.warpData, options.basisType, ...
                options.nBasis, options.propVarExplained, options.srvf);

            obj@mvBayes(bayesModel, X, Y, 'basisInfo', basisInfo, ...
                'nCores', options.nCores, ...
                'residSDExtract', options.residSDExtract, ...
                'samplesExtract', options.samplesExtract, ...
                'idxSamplesArg', options.idxSamplesArg);
        end

        function out = transformSaltelliMC(obj, saltelliMC)
            %TRANSFORMSALTELLIMC Map joint draws to functions on the original
            %   time scale.
            [nUse, N, nMVjoint] = size(saltelliMC);
            out = obj.basisInfo.toFunctions(reshape(saltelliMC, nUse*N, nMVjoint));
            out = reshape(out, nUse, N, []);
        end
    end
end
