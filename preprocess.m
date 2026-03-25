%% Configuration
addpath('./lib');
addpath('./CIFTI_read_save');

% 定义数据文件夹路径
data_folder = './data';

% 获取文件夹内所有 .nii 文件
nii_files = dir(fullfile(data_folder, '*.nii'));

% 初始化一个空的三维数组来存储所有组的数据
all_subjects = [];

% 对每个数据组进行处理
for i = 1:2:length(nii_files)
    % 获取左右脑文件名
    lh_file = fullfile(data_folder, nii_files(i).name);
    rh_file = fullfile(data_folder, nii_files(i+1).name);
    
    % 采样频率 of CCNP fMRI data
    Fs = 1/2.5; 
    
    % 加载左右脑数据
    nii_dataL = load_nii(lh_file); 
    imgL = squeeze(nii_dataL.img); 
    nii_dataR = load_nii(rh_file); 
    imgR = squeeze(nii_dataR.img); 
    
    % 数据预处理
    Normalized_imgL = Detrend_Filter(imgL, Fs);
    Normalized_imgR = Detrend_Filter(imgR, Fs);
    
    % 将左右脑处理后的数据拼接成二维数组
    combined_img = [Normalized_imgL; Normalized_imgR];
    
    % 打印当前拼接后的 all_subjects 的尺寸
    if isempty(all_subjects)
        all_subjects = combined_img;
        all_subjects = reshape(all_subjects, [size(all_subjects, 1), size(all_subjects, 2), 1]);
    else
        all_subjects = cat(3, all_subjects, combined_img);
    end

    % 打印拼接后的 all_subjects 的形状
    disp(['After adding subject ' num2str(i) ', the size of all_subjects is:']);
    disp(size(all_subjects));  % 打印拼接后的 all_subjects 的大小
end

% 保存三维数组为 .mat 文件
save(fullfile('./demo.mat'), 'all_subjects');
