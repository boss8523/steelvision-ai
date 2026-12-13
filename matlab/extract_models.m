function extract_models
models = dir('source/NEU_DET_*.mat');
if ~isfolder('build'), mkdir('build'); end
dataset = load('source/NEU_DET_DataSplit.mat');
test = dataset.imdsTest;
for file = models'
    id = erase(string(file.name), ["NEU_DET_", ".mat"]);
    if id == "DataSplit", continue; end
    s = load(fullfile(file.folder,file.name));
    keys = fieldnames(s);
    key = keys{find(startsWith(keys,'net'),1)};
    net = s.(key);
    layers = net.Layers;
    input = layers(1);
    classes = string(layers(end).Classes);
    info = struct('size',input.InputSize,'labels',classes,'layers',{{}});
    if isa(net,'DAGNetwork')
        links = net.Connections;
    else
        names = string({layers.Name})';
        links = table(names(1:end-1),names(2:end),'VariableNames',{'Source','Destination'});
    end
    fileID = fopen(fullfile('build',id+'.bin'),'w','ieee-le');
    cleanup = onCleanup(@() fclose(fileID));
    for i = 1:numel(layers)
        L = layers(i);
        type = extractAfter(string(class(L)), 'nnet.cnn.layer.');
        sources = string(links.Source(extractBefore(string(links.Destination)+"/","/")==L.Name));
        entry = struct('type',type,'name',L.Name,'sources',{cellstr(sources)});
        switch type
            case "ImageInputLayer"
                entry.mean = tensor(input.Mean,[1 3 1 1]);
                if strcmp(input.Normalization,'zscore')
                    entry.sd = tensor(input.StandardDeviation,[1 3 1 1]);
                else
                    assert(strcmp(input.Normalization,'zerocenter'));
                end
            case "Convolution2DLayer"
                entry.w = tensor(permute(L.Weights,[2 1 3 4]),[L.NumFilters L.NumChannels L.FilterSize]);
                entry.b = tensor(L.Bias,L.NumFilters);
                entry.stride = L.Stride;
                entry.dilation = L.DilationFactor;
                entry.pads = L.PaddingSize([1 3 2 4]);
            case "BatchNormalizationLayer"
                entry.scale = tensor(L.Scale,numel(L.Scale));
                entry.offset = tensor(L.Offset,numel(L.Offset));
                entry.mean = tensor(L.TrainedMean,numel(L.TrainedMean));
                entry.var = tensor(L.TrainedVariance,numel(L.TrainedVariance));
                entry.epsilon = L.Epsilon;
            case "MaxPooling2DLayer"
                entry.kernel = L.PoolSize;
                entry.stride = L.Stride;
                entry.pads = L.PaddingSize([1 3 2 4]);
            case "FullyConnectedLayer"
                entry.w = tensor(L.Weights',[L.OutputSize L.InputSize]);
                entry.b = tensor(L.Bias,L.OutputSize);
        end
        info.layers{end+1} = entry;
    end
    clear cleanup
    writeJSON(fullfile('build',id+'.json'),info);
    % Use identical resized uint8 tensors for MATLAB and ONNX verification.
    if all(isfile(test.Files))
        [~,~,extension] = fileparts(test.Files{1});
        copyfile(test.Files{1},fullfile('build',['smoke' extension]));
        n = numel(test.Files);
        truth = string(test.Labels);
        scores = zeros(n,numel(classes));
        predicted = strings(n,1);
        for start = 1:16:n
            ix = start:min(start+15,n);
            X = zeros([input.InputSize numel(ix)],'uint8');
            for j = 1:numel(ix)
                I = imread(test.Files{ix(j)});
                if size(I,3)==1, I = repmat(I,1,1,3); end
                X(:,:,:,j) = imresize(I,input.InputSize(1:2));
            end
            if start == 1, mode = 'w'; else, mode = 'a'; end
            if ~isempty(ix)
                fid = fopen(fullfile('build',id+'_samples.bin'),mode);
                fwrite(fid,permute(X,[2 1 3 4]),'uint8');
                fclose(fid);
            end
            [labels,scores(ix,:)] = classify(net,X,'ExecutionEnvironment','cpu');
            predicted(ix) = string(labels);
        end
        counts = confusionmat(truth,predicted,'Order',classes);
        writeJSON(fullfile('build',id+'_reference.json'),struct('count',n,'matrix',counts, ...
            'accuracy',mean(truth==predicted),'scores',scores));
    end
    fprintf('Extracted %s\n',id);
end
    function result = tensor(value,shape)
        assert(numel(value)==prod(shape))
        result = struct('offset',ftell(fileID),'shape',shape);
        assert(fwrite(fileID,single(value),'single')==numel(value));
    end
end

function writeJSON(path,value)
fid = fopen(path,'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s',jsonencode(value));
end
