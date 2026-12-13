diary('inspection.txt');
for f=dir('source/*.mat')'
    fprintf('\n%s\n', f.name);
    p=fullfile(f.folder,f.name);
    disp(struct2table(whos('-file',p), 'AsArray',true));
    s=load(p);
    for key=string(fieldnames(s))'
        v=s.(key);
        if isa(v,'DAGNetwork') || isa(v,'SeriesNetwork') || isa(v,'dlnetwork')
            disp(v.Layers(1));
            disp(v.Layers(1).InputSize);
            disp(v.Layers(1).Normalization);
            disp(v.Layers(end));
            if isprop(v.Layers(end),'Classes'), disp(string(v.Layers(end).Classes)); end
            disp(unique(string(arrayfun(@class,v.Layers,'UniformOutput',false))));
        elseif isa(v,'matlab.io.datastore.ImageDatastore')
            fprintf('%s: %d file references, %d available\n',key,numel(v.Files),nnz(isfile(v.Files)));
            disp(countEachLabel(v));
        elseif isnumeric(v) && numel(v)<=100
            fprintf('%s\n',key); disp(v);
        end
    end
end
disp(which('exportONNXNetwork'));
diary off;