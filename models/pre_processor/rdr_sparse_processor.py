'''
* Copyright (c) AVELab, KAIST. All rights reserved.
* author: Donghee Paek & Kevin Tirta Wijaya, AVELab, KAIST
* e-mail: donghee.paek@kaist.ac.kr, kevin.tirta@kaist.ac.kr
'''

import torch
import torch.nn as nn
import time


from spconv.pytorch.utils import PointToVoxel

class RadarSparseProcessor(nn.Module):
    def __init__(self, cfg):
        super(RadarSparseProcessor, self).__init__()
        self.cfg = cfg

        self.cfg_dataset_ver2 = self.cfg.get('cfg_dataset_ver2', False)
        if self.cfg_dataset_ver2:
            cfg_ds = self.cfg.DATASET
            roi = cfg_ds.roi
            x_min, y_min, z_min, x_max, y_max, z_max = roi.xyz
            self.min_roi = [x_min, y_min, z_min]
            self.grid_size = roi.grid_size
            self.input_dim = cfg.MODEL.PRE_PROCESSOR.INPUT_DIM

            self.is_with_simplified_pointnet = cfg.MODEL.PRE_PROCESSOR.SIMPLIFIED_POINTNET.IS_WITH_SIMPLIFIED_POINTNET
            if self.is_with_simplified_pointnet:
                out_channel = cfg.MODEL.PRE_PROCESSOR.SIMPLIFIED_POINTNET.OUT_CHANNEL
                cfg.MODEL.PRE_PROCESSOR.INPUT_DIM = out_channel
                self.simplified_pointnet = nn.Linear(self.input_dim, out_channel, bias=False)
                self.pooling_method = cfg.MODEL.PRE_PROCESSOR.SIMPLIFIED_POINTNET.POOLING

            max_vox_percentage = 0.25
            x_size = int(round((x_max-x_min)/self.grid_size))
            y_size = int(round((y_max-y_min)/self.grid_size))
            z_size = int(round((z_max-z_min)/self.grid_size))
      #      self.pre_time = 0
            max_num_vox = int(x_size*y_size*z_size*max_vox_percentage)
            self.gen_voxels = PointToVoxel(
                vsize_xyz = [self.grid_size, self.grid_size, self.grid_size],
                coors_range_xyz = roi.xyz,
                num_point_features = self.input_dim,
                max_num_voxels = max_num_vox,
                max_num_points_per_voxel = 4,
                device= torch.device('cuda')
            )
        else: #skip
            self.roi = cfg.DATASET.RDR_SP_CUBE.ROI

            x_min, x_max = self.roi['x']
            y_min, y_max = self.roi['y']
            z_min, z_max = self.roi['z']
            self.min_roi = [x_min, y_min, z_min]

            self.grid_size = cfg.DATASET.RDR_SP_CUBE.GRID_SIZE
            self.input_dim = cfg.MODEL.PRE_PROCESSOR.INPUT_DIM

            if self.cfg.DATASET.RDR_SP_CUBE.METHOD == 'quantile':
                self.type_data = 0
            else:
                print('* Exception error (Pre-processor): check RDR_SP_CUBE.METHOD')

    #def init_time():
    #    pre_time = 0

    #def get_time(duration):
    #    pre_time = pre_time + duration 
    #    return pre_time

    def forward(self, dict_item):
        start_time = time.time()        
        if self.cfg_dataset_ver2:
            temp_1_time = time.time()
            rdr_sparse = dict_item['rdr_sparse'].cuda()
            batch_indices = dict_item['batch_indices_rdr_sparse'].cuda()
            temp_2_time = time.time()
            #print('pre process test', temp_2_time - temp_1_time)
            batch_voxel_features, batch_voxel_coords, batch_num_pts_in_voxels = [], [], []
            voxel_start_time = time.time()
            print('sungeun_test - rdr_sparse : ', rdr_sparse.shape) #[1443941, 4] all points after batch and ROI
            
#            try:
#                data_dict = torch.load('sp_data_voxel.pt')
#                voxel_features_list = list(data_dict.get('voxel_features', []))
#                voxel_coords_list = list(data_dict.get('voxel_coords', []))
#                vox_in_list = list(data_dict.get('vox_in', []))

#           except FileNotFoundError:
#                data_dict = dict()
#                voxel_features_list = []
#                voxel_coords_list = []
#                vox_in_list = []

            for batch_idx in range(dict_item['batch_size']):
                corr_ind = torch.where(batch_indices == batch_idx)
                vox_in = rdr_sparse[corr_ind[0],:]
                #print('sungeun_test - rdr_sparse : ', vox_in.shape) #all point after ROI

                #print('sungeun_test - vozin : ', vox_in.shape) # one batch point num
                voxel_features, voxel_coords, voxel_num_points = self.gen_voxels(vox_in)
                #voxel_feature.shape = 86400,4,4
                #voxel_coords = 86400,3
                #voxel_num_points = 86400
                voxel_batch_idx = torch.full((voxel_coords.shape[0], 1), batch_idx, device=rdr_sparse.device, dtype=torch.int64)
                voxel_coords = torch.cat((voxel_batch_idx, voxel_coords), dim=-1) # bzyx

                batch_voxel_features.append(voxel_features)
                batch_voxel_coords.append(voxel_coords)
                batch_num_pts_in_voxels.append(voxel_num_points)


            voxel_end_time = time.time()
            #print('voxel gen time - ', voxel_end_time - voxel_start_time)
            #print('voxel sparsity - ', torch.count_nonzero(voxel_features) / voxel_features.numel())

            #print('batch_voxel_features', voxel_features.shape, voxel_num_points, voxel_coords.shape)
            voxel_features, voxel_coords, voxel_num_points = torch.cat(batch_voxel_features), torch.cat(batch_voxel_coords), torch.cat(batch_num_pts_in_voxels)
#            vox_in_list.append(rdr_sparse.cpu())
#            voxel_features_list.append(voxel_features.cpu())
#            voxel_coords_list.append(voxel_coords.cpu())

#            data_dict = dict()    
#            data_dict = {'voxel_features': voxel_features_list, 'voxel_coords' : voxel_coords_list, 'vox_in' : vox_in_list} 
                # Save the dictionary to a file
            
#            torch.save(data_dict, 'sp_data_voxel.pt')

#            print('voxel_features 1', voxel_features[0:10], voxel_features.shape)
            # voxel_feature.shape : [691200, 4, 4]              
            if self.is_with_simplified_pointnet:
                a_time = time.time()
                voxel_features = self.simplified_pointnet(voxel_features)
                b_time = time.time()
                #print('fc time - ', b_time - a_time)
                print('voxel sparsity after fc - ', torch.count_nonzero(voxel_features) / voxel_features.numel())           
                print('voxel_features 2', voxel_features.shape)
                # voxel_feature.shape : [691200, 4, 32]     
                if self.pooling_method == 'max':
                    c_time = time.time()
                    voxel_features = torch.max(voxel_features, dim=1, keepdim=False)[0]
                    d_time = time.time()
                    #print('maxpool time - ', d_time - c_time)
                    print('voxel sparsity after pool - ', torch.count_nonzero(voxel_features) / voxel_features.numel())    
                    #print('voxel_features 3', voxel_features, voxel_features.shape)
                    # voxel_feature.shape : [691200, 32]
                elif self.pooling_method == 'mean':
                    voxel_features = voxel_features.sum(dim=1, keepdim=False)
                    normalizer = torch.clamp_min(voxel_num_points.view(-1,1), min=1.0).type_as(voxel_features)
                    voxel_features = voxel_features/normalizer
            else:
                voxel_features = voxel_features.sum(dim=1, keepdim=False)
                normalizer = torch.clamp_min(voxel_num_points.view(-1,1), min=1.0).type_as(voxel_features)
                voxel_features = voxel_features/normalizer
            
            dict_item['sp_features'] = voxel_features.contiguous()
            dict_item['sp_indices'] = voxel_coords.int()
            '''
            try:
                data_dict = torch.load('sp_data.pt')
                sp_features_list = list(data_dict.get('sp_features', []))
                sp_indices_list = list(data_dict.get('sp_indices', []))

            except FileNotFoundError:
                data_dict = dict()
                sp_features_list = []
                sp_indices_list = []

            sp_features_list.append(dict_item['sp_features'].cpu())
            sp_indices_list.append(dict_item['sp_indices'].cpu())

            data_dict = dict()
            data_dict = {'sp_features': sp_features_list, 'sp_indices' : sp_indices_list} 
            # Save the dictionary to a file
            torch.save(data_dict, 'sp_data.pt')
            '''
        else: #skip
            if self.type_data == 0:
                sp_cube = dict_item['rdr_sparse_cube'].cuda()
                B, N, C = sp_cube.shape

                list_batch_indices = []
                for batch_idx in range(B):
                    batch_indices = torch.full((N,1), batch_idx, dtype = torch.long)
                    list_batch_indices.append(batch_indices)
                sp_indices = torch.cat(list_batch_indices).cuda() # (N_1+...+N_B,1) -> 4=idx,z,y,x
                sp_cube = sp_cube.view(B*N, C) # (N_1+...+N_B,C)
                
                # Cut Doppler if self.input_dim = 4
                sp_cube = sp_cube[:,:self.input_dim]
                # print(sp_cube.shape)

                # Get z, y, x coord
                x_min, y_min, z_min = self.min_roi
                grid_size = self.grid_size
                x_coord, y_coord, z_coord = sp_cube[:, 0:1], sp_cube[:, 1:2], sp_cube[:, 2:3]

                z_ind = torch.ceil((z_coord-z_min) / grid_size).long()
                y_ind = torch.ceil((y_coord-y_min) / grid_size).long()
                x_ind = torch.ceil((x_coord-x_min) / grid_size).long() # -40.2 -> 0 for y

                sp_indices = torch.cat((sp_indices, z_ind, y_ind, x_ind), dim = -1)

                dict_item['sp_features'] = sp_cube
                dict_item['sp_indices'] = sp_indices
        end_time = time.time() 
        duration = end_time - start_time
        #get_time(duration)
        #dict_item['pre_time'] = dict_item['pre_time'] + duration

        print('pre-processing - {:.5f} s.'.format(duration))         
        return dict_item
