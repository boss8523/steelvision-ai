% Package the original held-out NEU-DET images and their saved labels.
split = load('source/NEU_DET_DataSplit.mat','imdsTest');
test = split.imdsTest;
assert(numel(test.Files)==180 && all(isfile(test.Files)), ...
    'All 180 original held-out images must be available.');
stage = fullfile(pwd,'build','test-images');
if ~isfolder(stage), mkdir(stage); end
labels = string(test.Labels);
names = strings(size(labels));
for k = 1:numel(labels)
    [~,~,extension] = fileparts(test.Files{k});
    names(k) = sprintf('%03d%s',k,lower(extension));
    copyfile(test.Files{k},fullfile(stage,names(k)));
end
manifest = struct('label',cellstr(labels),'name',cellstr(names));
fid = fopen(fullfile(stage,'manifest.json'),'w');
fprintf(fid,'%s',jsonencode(manifest));
fclose(fid);
zip(fullfile(pwd,'models','test-images.zip'),[names;"manifest.json"],stage);
