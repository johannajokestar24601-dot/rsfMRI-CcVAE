%% valdata 
% preprocess fMRI data for the CcAE
load ./data.mat
disp(['Loaded all_subjects with shape: ', mat2str(size(all_subjects))]); % 打印加载数据的形状
%% Configuration
addpath('./lib');
addpath('./CIFTI_read_save')
Normalized_fMRI=[];
%% Preprocess
% sampling frequency of HCP fMRI data
for i=1:size(all_subjects, 3) % 修改为动态获取全脑个数
    disp(['Processing subject ', num2str(i)]);
    Fs = 1/0.72; 
    im_size = 192;
    LSphere_filepath = './fsaverage5_lh_pial.surf.gii';
    RSphere_filepath = './fsaverage5_rh_pial.surf.gii';
    %load(Preprocessed_fMRI_filepath)
    Normalized_imgL=squeeze(all_subjects(1:10242,:,i));
    Normalized_imgR=squeeze(all_subjects(10242+1:10242*2,:,i));
    Left_fMRI = Normalized_imgL;
    Right_fMRI = Normalized_imgR;
    fMRI=[Left_fMRI;Right_fMRI];
    disp(['Subject ', num2str(i), ' fMRI shape: ', mat2str(size(fMRI))]); % 打印处理后 fMRI 的形状
    
    % 检查是否有 NaN 数据
    nan_count = sum(isnan(fMRI(:)));
    disp(['Subject ', num2str(i), ' NaN count: ', num2str(nan_count)]);
    
    % extract the first time point from fMRI
    Sample_Data = fMRI(:,1);
    Sample_Data_Left = Left_fMRI(:,1);
    Sample_Data_Right = Right_fMRI(:,1);
    
    %% get voxels in 59412 space
    % create logical vector corresponding to which voxels have nan value
    % voxels with nan value are not valid values
    voxel_valid = ~isnan(Sample_Data);
    voxel_valid_L = ~isnan(Sample_Data_Left);
    voxel_valid_R = ~isnan(Sample_Data_Right);
    
    % remove nan values from the sample data
    Sample_Data_no_nan = Sample_Data(voxel_valid);
    Sample_Data_no_nan_Left = Sample_Data_Left(voxel_valid_L);
    Sample_Data_no_nan_Right = Sample_Data_Right(voxel_valid_R);
    
    %% save Normalized_fMRI as a mat file
    prev_size = size(Normalized_fMRI, 2);
    Normalized_fMRI = [Normalized_fMRI fMRI(voxel_valid,:)];
    new_size = size(Normalized_fMRI, 2);
    disp(['Subject ', num2str(i), ' Normalized_fMRI shape before: [', mat2str(size(Normalized_fMRI, 1)), ' ', num2str(prev_size), ']']);
    disp(['Subject ', num2str(i), ' Normalized_fMRI shape after: [', mat2str(size(Normalized_fMRI, 1)), ' ', num2str(new_size), ']']);
    
    %% load coordanite values from spherical templates
    % read in left/right hemisphere spherical templates (gifti geometry format)
    lb = gifti(LSphere_filepath);
    rb = gifti(RSphere_filepath);
    % calculate the azimuth and elevation coordinates for each voxel
    % do only for the valid voxels with non-nan values
    [L_az_nonan, L_el_nonan, R_az_nonan, R_el_nonan] = Dimension_Reduction_Surface(voxel_valid,lb,rb); 
    
    %% Mask generation
    % initialize mask vectors for left/right cortex
    Left_Mask = ones(length(Sample_Data_Left),1);
    Right_Mask = ones(length(Sample_Data_Right),1);
    % input a zero in rows that correspond to voxels with nan value
    Left_Mask(isnan(Sample_Data_Left))=0;
    Right_Mask(isnan(Sample_Data_Right))=0;
    
    % create a vector of ones to pass into Dimension_Reduction_Surface
    voxel_all = true(length(voxel_valid),1);
    
    % same calculation of azimuth and elevation coordinates for each voxel
    % but do for all the voxels (with/wihout nan values)
    [L_az, L_el, R_az, R_el] = Dimension_Reduction_Surface(voxel_all,lb,rb); 
    
    % transform angles and create grid (for data with nan values)
    [T_L_az, T_L_el, T_R_az, T_R_el, X, Y] = Create_Grid(im_size, L_az, L_el, R_az, R_el);
    
    % generate L/R masks for im_size x im_size grid
    [Regular_Grid_Left_Mask, Regular_Grid_Right_Mask] = Mask_Generation(im_size, Left_Mask, Right_Mask, T_L_az, T_L_el, T_R_az, T_R_el, X, Y);
    
    % save the masks for the im_size x im_size grid
    save('./result/MSE_Mask.mat','Regular_Grid_Left_Mask','Regular_Grid_Right_Mask');
    
    %% grid mapping
    % transform angles and create grid (for data without nan values)
    [T_L_az_nonan, T_L_el_nonan, T_R_az_nonan, T_R_el_nonan, X, Y] = Create_Grid(im_size, L_az_nonan, L_el_nonan, R_az_nonan, R_el_nonan);
    
    % generate map for voxel data to 2D grid and its inverse map for L hemi
    % save the grid mapping and inverse grid mapping for L hemi
    [grid_mapping, inverse_transformation, transformed_gridmap_L, Loss_Rate_L] = Geometric_Reformatting_fMRI2Grid_NN(im_size, T_L_az_nonan, T_L_el_nonan, X,Y, Sample_Data_no_nan_Left);
    save(['./result/Left_fMRI2Grid_',num2str(im_size),'_by_',num2str(im_size),'_NN.mat'],'grid_mapping','inverse_transformation')
    
    % generate map for voxel data to 2D grid and its inverse map for R hemi
    % save the grid mapping and inverse grid mapping for R hemi
    [grid_mapping, inverse_transformation, transformed_gridmap_R, Loss_Rate_R] = Geometric_Reformatting_fMRI2Grid_NN(im_size, T_R_az_nonan, T_R_el_nonan, X,Y, Sample_Data_no_nan_Right);
    save(['./result/Right_fMRI2Grid_',num2str(im_size),'_by_',num2str(im_size),'_NN.mat'],'grid_mapping','inverse_transformation')

end
%% generate hdf5 format for Pytorch dataloader
% data_prep.py driver
save('./data/fMRI.mat','Normalized_fMRI');
system('python ./lib/data_prep2.py --fmri-path ./data --trans-path ./result --output-path ./data');