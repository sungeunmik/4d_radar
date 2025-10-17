'''
* Copyright (c) AVELab, KAIST. All rights reserved.
* author: Donghee Paek & Kevin Tirta Wijaya, AVELab, KAIST
* e-mail: donghee.paek@kaist.ac.kr, kevin.tirta@kaist.ac.kr
'''

import torch
import torch.nn as nn
import time

import spconv.pytorch as spconv
from einops.layers.torch import Rearrange

from .split_voxels import check_repeat, split_voxels_v2
from .quant_layer import *

class RadarSparseBackbone(nn.Module):
    def __init__(self, cfg):
        super(RadarSparseBackbone, self).__init__()
        self.cfg = cfg

        self.cfg_dataset_ver2 = self.cfg.get('cfg_dataset_ver2', False)
        if self.cfg_dataset_ver2:
            roi = self.cfg.DATASET.roi
            x_min, y_min, z_min, x_max, y_max, z_max = roi.xyz
            grid_size = roi.grid_size
        else:
            self.roi = cfg.DATASET.RDR_SP_CUBE.ROI
            grid_size = cfg.DATASET.RDR_SP_CUBE.GRID_SIZE

            x_min, x_max = self.roi['x']
            y_min, y_max = self.roi['y']
            z_min, z_max = self.roi['z']

        z_shape = int(round((z_max-z_min) / grid_size))
        y_shape = int(round((y_max-y_min) / grid_size))
        x_shape = int(round((x_max-x_min) / grid_size))

        self.spatial_shape = [z_shape, y_shape, x_shape]

        cfg_model = self.cfg.MODEL
        input_dim = cfg_model.PRE_PROCESSOR.INPUT_DIM # 32
        list_enc_channel = cfg_model.BACKBONE.ENCODING.CHANNEL
        list_enc_padding = cfg_model.BACKBONE.ENCODING.PADDING
        self.list_enc_stride  = cfg_model.BACKBONE.ENCODING.STRIDE # STRIDE:  [1, 2, 2]
        
        self.z_score = [-1.28, 0.53, 0.53]  # Pruning threshold
        self.z_score_subm = [-0.25, -0.25, -0.25]
        #self.min_voxel = [8000, 3000, 3000]    
        self.min_voxel = [0, 0, 0]    

        #self.prune_layer = [False, False, False]
        #self.prune_layer_subm = [False, False, False]


        self.prune_layer = [True, True, True]
        self.prune_layer_subm = [True, True, True]
        self.prune_option = 0 #3
        # 1x1 conv / 4->ENCODING.CHANNEL[0]
        self.input_conv = spconv.SparseConv3d(
            in_channels=input_dim, out_channels=list_enc_channel[0],
            kernel_size=1, stride=1, padding=0, dilation=1, indice_key = 'sp0') 
       
        self.bn_common = nn.BatchNorm1d(list_enc_channel[0])
        # encoder
        self.num_layer = len(list_enc_channel)
        for idx_enc in range(self.num_layer):
            if idx_enc == 0:
                temp_in_ch = list_enc_channel[0] # in [64, 128, 256]
            else:
                temp_in_ch = list_enc_channel[idx_enc-1] # in [64, 128, 256]
            temp_ch = list_enc_channel[idx_enc]
            temp_pd = list_enc_padding[idx_enc] #PADDING: [1, 1, 1]

            setattr(self, f'spconv{idx_enc}', \
                QuantSparseConv3d(in_channels=temp_in_ch, out_channels=temp_ch, kernel_size=(3, 3, 3), \
                    stride=self.list_enc_stride[idx_enc], padding=temp_pd, dilation=1, indice_key=f'sp{idx_enc}'))
            setattr(self, f'subm_low{idx_enc}', \
                QuantSubMConv3d(in_channels=temp_in_ch, out_channels=temp_ch, kernel_size=3, \
                    stride=self.list_enc_stride[idx_enc], padding=temp_pd, dilation=1, indice_key=f'spm_low{idx_enc}'))
            #setattr(self, f'low_downsample{idx_enc}', \
                #spconv.SparseMaxPool3d(kernel_size=self.list_enc_stride[idx_enc], stride=self.list_enc_stride[idx_enc], indice_key=f'low_down{idx_enc}'))

            setattr(self, f'bn{idx_enc}', nn.BatchNorm1d(temp_ch))
            setattr(self, f'subm{idx_enc}a', \
                QuantSubMConv3d(in_channels=temp_ch, out_channels=temp_ch, kernel_size=3, stride=1, padding=0, dilation=1, indice_key=f'subm{idx_enc}'))
            setattr(self, f'bn{idx_enc}a', nn.BatchNorm1d(temp_ch))
            setattr(self, f'subm{idx_enc}b', \
                QuantSubMConv3d(in_channels=temp_ch, out_channels=temp_ch, kernel_size=3, stride=1, padding=0, dilation=1, indice_key=f'subm{idx_enc}'))
            setattr(self, f'bn{idx_enc}b', nn.BatchNorm1d(temp_ch))

        # to BEV
        list_bev_channel = cfg_model.BACKBONE.TO_BEV.CHANNEL
        list_bev_kernel = cfg_model.BACKBONE.TO_BEV.KERNEL_SIZE
        list_bev_stride = cfg_model.BACKBONE.TO_BEV.STRIDE
        list_bev_padding = cfg_model.BACKBONE.TO_BEV.PADDING
        if cfg_model.BACKBONE.TO_BEV.IS_Z_EMBED: #skip
            self.is_z_embed = True
            for idx_bev in range(self.num_layer):
                setattr(self, f'chzcat{idx_bev}', Rearrange('b c z y x -> b (c z) y x'))
                temp_in_channel = int(list_enc_channel[idx_bev]*z_shape/(2**idx_bev))
                temp_out_channel = list_bev_channel[idx_bev]
                setattr(self, f'convtrans2d{idx_bev}', \
                    nn.ConvTranspose2d(in_channels=temp_in_channel, out_channels=temp_out_channel, \
                        kernel_size=list_bev_kernel[idx_bev], stride=list_bev_stride[idx_bev], padding=list_bev_padding[idx_bev]))
                setattr(self, f'bnt{idx_bev}', nn.BatchNorm2d(temp_out_channel))
        else:
            self.is_z_embed = False
            for idx_bev in range(self.num_layer):
                temp_enc_ch = list_enc_channel[idx_bev] # in [64, 128, 256] / ENCODING.CHANNEL
                temp_out_channel = list_bev_channel[idx_bev] # in [256, 256, 256] 
                z_kernel_size = int(z_shape/(2**idx_bev))
                # print(z_kernel_size) #[24, 12, 6]
                setattr(self, f'toBEV{idx_bev}', \
                    QuantSparseConv3d(in_channels=temp_enc_ch, \
                        out_channels=temp_enc_ch, kernel_size=(z_kernel_size, 1, 1)))
                setattr(self, f'bnBEV{idx_bev}', \
                    nn.BatchNorm1d(temp_enc_ch))
                setattr(self, f'convtrans2d{idx_bev}', \
                    QuantConvTranspose2d(in_channels=temp_enc_ch, out_channels=temp_out_channel, \
                        kernel_size=list_bev_kernel[idx_bev], stride=list_bev_stride[idx_bev],  padding=list_bev_padding[idx_bev]))
                setattr(self, f'bnt{idx_bev}', nn.BatchNorm2d(temp_out_channel))
        
        # activation
        self.relu = nn.ReLU()

    def sparse_stride_downsample(self, sparse_tensor, stride=2):
        """
        Downsamples a sparse tensor by taking every 'stride' element in spatial dimensions.
        """
        features = sparse_tensor.features
        indices = sparse_tensor.indices

        # Apply stride-2 slicing in spatial dimensions (x, y, z)
        mask = (indices[:, 1:] % stride == 0).all(dim=1)  # Keep only indices divisible by stride
        new_indices = indices[mask]
        new_features = features[mask]
        
        # Update indices by integer division (stride-based downsampling)
        new_indices[:, 1:] //= stride

        # Update spatial shape
        new_spatial_shape = [s // stride for s in sparse_tensor.spatial_shape]
        
        return spconv.SparseConvTensor(new_features, new_indices, new_spatial_shape, sparse_tensor.batch_size)

    def calculate_affected_voxels(self, sparse_tensor, stride):
        """
        Calculate affected voxels in a sparse tensor for a stride-2 submanifold convolution.
        
        Args:
            sparse_tensor: spconv.SparseConvTensor
                Input sparse tensor containing indices and features.
            stride: int
                Stride of the convolution (e.g., 2 for stride-2).
        
        Returns:
            affected_indices: torch.Tensor
                Indices of affected voxels in the sparse tensor.
        """
        # Extract indices from the sparse tensor
        indices = sparse_tensor.indices  # Shape: (N, 4) -> [batch_idx, x, y, z]
        spatial_coords = indices[:, 1:]  # Extract only the spatial dimensions (x, y, z)
        
        # Calculate the grid-aligned mask (stride alignment)
        grid_mask = (spatial_coords % stride == 0).all(dim=1)
        # Filter for aligned active voxels
        aligned_indices = indices[grid_mask]
        # Further refinement: Check if active voxels lie within receptive field
        # (For simplicity, assuming kernel size and dilation won't expand beyond stride)
        receptive_field_mask = torch.ones_like(grid_mask, dtype=torch.bool)  # Adjust logic if necessary
        
        # Combine masks
        affected_indices = aligned_indices[receptive_field_mask[grid_mask]]
        
        return affected_indices
     
    def sigmoid(self, x):
        y = torch.clamp(x.sigmoid(), min=1e-4, max=1 - 1e-4)
        return y

    def prune_features_full(self, input_sp_tensor, idx_layer):
        
        features = input_sp_tensor.features  # Shape: [N, C]
        voxel_importance = torch.abs(features).sum(dim=1) / features.shape[1]  # Mean of absolute values
        #voxel_importance = torch.sigmoid(voxel_importance)  # Apply sigmoid for normalization
        
        threshold = voxel_importance.mean() + self.z_score[idx_layer] * voxel_importance.std()
        # Step 2: Sort importance scores and determine the top-k threshold
        print(threshold) 

        high_score_mask = voxel_importance > threshold
        low_score_mask = ~high_score_mask  # Logical NOT for low scores
 
        # Extract indices and features for high and low score regions
        high_indices = high_score_mask.nonzero(as_tuple=True)[0]
        low_indices = low_score_mask.nonzero(as_tuple=True)[0]

        high_features = input_sp_tensor.features[high_indices]
        low_features = input_sp_tensor.features[low_indices]

        high_indices = input_sp_tensor.indices[high_indices]
        low_indices = input_sp_tensor.indices[low_indices]

        # Handle edge cases
        if high_features.numel() == 0:
            print(f"Warning: No high-score voxels at layer {idx_layer}")
        if low_features.numel() == 0:
            print(f"Warning: No low-score voxels at layer {idx_layer}")
        # Create separate SparseConvTensors for high and low scores
        high_sp_tensor = spconv.SparseConvTensor(
            features=high_features,
            indices=high_indices,
            spatial_shape=input_sp_tensor.spatial_shape,
            batch_size=input_sp_tensor.batch_size
        )
        low_sp_tensor = spconv.SparseConvTensor(
            features=low_features,
            indices=low_indices,
            spatial_shape=input_sp_tensor.spatial_shape,
            batch_size=input_sp_tensor.batch_size
        )

        return high_sp_tensor, low_sp_tensor

    def prune_features(self, input_sp_tensor, idx_layer, z_score):
            features = input_sp_tensor.features  # Shape: [N, C]
            indices = input_sp_tensor.indices  # Shape: [N, D]
            batch_size = input_sp_tensor.batch_size
            spatial_shape = input_sp_tensor.spatial_shape
            min_active_voxels = self.min_voxel[idx_layer]

            high_features_list = []
            high_indices_list = []
            low_features_list = []
            low_indices_list = []

            
            for batch_idx in range(batch_size):
                batch_mask = indices[:, 0] == batch_idx
                batch_features = features[batch_mask]
                batch_indices = indices[batch_mask]
                voxel_importance = torch.abs(batch_features).sum(dim=1) / batch_features.shape[1]

                #voxel_importance = torch.sigmoid(voxel_importance) or normalization
                num_voxels = voxel_importance.shape[0]

                if num_voxels == 0:
                    print(f"Warning: No voxels in batch {batch_idx} at layer {idx_layer}")
                    continue

                if num_voxels < min_active_voxels:
                    print(f"Batch {batch_idx}: Active voxels ({num_voxels}) are less than the minimum ({min_active_voxels}). All voxels will be high_score.")
                    high_features_list.append(batch_features)
                    high_indices_list.append(batch_indices)
                    continue
                
                threshold = voxel_importance.mean() + z_score * voxel_importance.std()
                # Step 2: Sort importance scores and determine the top-k threshold
                #print(threshold) 

                high_score_mask = voxel_importance > threshold
                low_score_mask = ~high_score_mask  # Logical NOT for low scores


                high_features_list.append(batch_features[high_score_mask])
                high_indices_list.append(batch_indices[high_score_mask])

                low_features_list.append(batch_features[low_score_mask])
                low_indices_list.append(batch_indices[low_score_mask])

            high_features = torch.cat(high_features_list, dim=0) if high_features_list else torch.empty(0, features.shape[1])
            high_indices = torch.cat(high_indices_list, dim=0) if high_indices_list else torch.empty(0, indices.shape[1])
            low_features = torch.cat(low_features_list, dim=0) if low_features_list else torch.empty(0, features.shape[1])
            low_indices = torch.cat(low_indices_list, dim=0) if low_indices_list else torch.empty(0, indices.shape[1])

            if high_features.numel() == 0:
                print(f"Warning: No high-score voxels at layer {idx_layer}")
            if low_features.numel() == 0:
                print(f"Warning: No low-score voxels at layer {idx_layer}")
                return input_sp_tensor, None

            high_sp_tensor = spconv.SparseConvTensor(
                features=high_features,
                indices=high_indices,
                spatial_shape=spatial_shape,
                batch_size=batch_size
            )
            low_sp_tensor = spconv.SparseConvTensor(
                features=low_features,
                indices=low_indices,
                spatial_shape=spatial_shape,
                batch_size=batch_size
            )
            return high_sp_tensor, low_sp_tensor

    def concat(self, high_features_processed, low_features_processed, remove_repeat=True):
        x_features = torch.cat([high_features_processed.features, low_features_processed.features], dim=0)

        x_indices = torch.cat([high_features_processed.indices, low_features_processed.indices], dim=0)
        if remove_repeat:
            # Remove duplicates using check_repeat
            index = x_indices[:, 0]  # Batch index
            features_out_list = []
            indices_coords_out_list = []
            
            for b in range(high_features_processed.batch_size):
                # Filter features and indices for the current batch
                batch_index = index == b
                batch_features = x_features[batch_index]
                batch_indices = x_indices[batch_index]
                
                # Remove duplicates in the current batch
                features_out, indices_coords_out, _ = check_repeat(batch_features, batch_indices, flip_first=False)
                
                # Collect the outputs for all batches
                features_out_list.append(features_out)
                indices_coords_out_list.append(indices_coords_out)
            
            # Combine results from all batches
            x_features = torch.cat(features_out_list, dim=0)
            x_indices = torch.cat(indices_coords_out_list, dim=0)

        # Create a new SparseConvTensor with concatenated features and indices
        return spconv.SparseConvTensor(
            features=x_features,
            indices=x_indices,
            spatial_shape=high_features_processed.spatial_shape,
            batch_size=high_features_processed.batch_size
        )

    def forward(self, dict_item):
        print(self.z_score, self.z_score_subm, self.min_voxel, self.prune_layer, self.prune_layer_subm)
        start_time = time.time()  
        sparse_features, sparse_indices = dict_item['sp_features'], dict_item['sp_indices']

        input_sp_tensor = spconv.SparseConvTensor(
            features=sparse_features,
            indices=sparse_indices.int(),
            spatial_shape=self.spatial_shape,
            batch_size=dict_item['batch_size']
        )
        temp_A_time = time.time() 
        print('before prune', input_sp_tensor.features.shape) #[691200, 32] 
        
        ## 1st capture
        try:
            data_dict = torch.load('/root/share/sp_data_3d_start.pt')
            sp_indices_list = list(data_dict.get('sp_indices', []))
            sp_values_list = list(data_dict.get('sp_features', []))
            spatial_shapes = list(data_dict.get('spatial_shapes', []))   
        except FileNotFoundError:
            sp_indices_list = []
            sp_values_list = []
            spatial_shapes = []

        # Append current data
        sp_indices_list.append(dict_item['sp_indices'].cpu())
        sp_values_list.append(dict_item['sp_features'].cpu())
        spatial_shapes.append(self.spatial_shape)

        # Save to new dictionary
        data_dict = {
            'sp_indices': sp_indices_list,
            'sp_features': sp_values_list,
            'spatial_shapes': spatial_shapes
        }

        # Save the dictionary to file
        torch.save(data_dict, '/root/share/sp_data_3d_start.pt')
        
        #input_sp_tensor_high_score, input_sp_tensor_low_score  = self.prune_features(input_sp_tensor)  
        #print('after prune high', input_sp_tensor_high_score)
        #print('after prune low', input_sp_tensor_low_score)

        x = self.input_conv(input_sp_tensor)
        #print(self.input_conv.weight.shape)
        #x = x.replace_feature(self.bn_common(x.features))
        #x = x.replace_feature(self.relu(x.features))
        
        print('common spconv shape', x.dense().shape, x.features.shape) #[691200, 64]
        print('common spconv weight density', torch.count_nonzero(self.input_conv.weight) / self.input_conv.weight.numel())
        try:
            data_dict = torch.load('/root/share/sp_data_3d_common.pt')
            sp_indices_list = list(data_dict.get('sp_indices', []))
            sp_values_list = list(data_dict.get('sp_features', []))
            spatial_shapes = list(data_dict.get('spatial_shapes', []))   
            
        except FileNotFoundError:
            sp_indices_list = []
            sp_values_list = []
            spatial_shapes = []

        # Append current data
        sp_indices_list.append(x.indices.cpu())
        sp_values_list.append(x.features.cpu())
        spatial_shapes.append(x.spatial_shape)

        # Save to new dictionary
        data_dict = {
            'sp_indices': sp_indices_list,
            'sp_features': sp_values_list,
            'spatial_shapes': spatial_shapes

        }

        # Save the dictionary to file
        torch.save(data_dict, '/root/share/sp_data_3d_common.pt')
        
        temp_B_time = time.time() 
        #print('common spconv time', temp_B_time - temp_A_time)  
        list_bev_features = []
        for idx_layer in range(self.num_layer): # 0, 1, 2
            temp_C_time = time.time()



            if self.prune_layer[idx_layer] : 

                input_sp_tensor_high_score, input_sp_tensor_low_score  = self.prune_features(x, idx_layer, self.z_score[idx_layer]) 
                
                if input_sp_tensor_low_score is None:
                    print(f"Layer {idx_layer}: Skipping further processing for low-score voxels.")
                    high = getattr(self, f'spconv{idx_layer}')(input_sp_tensor_high_score)
                    print(idx_layer, '- high conv shape - ', high.dense().shape, high.features.shape, high.indices.shape) 
            
                    x = high
                    
                else:          
                    print('after prune high', input_sp_tensor_high_score, input_sp_tensor_high_score.dense().shape)
                    print('after prune low', input_sp_tensor_low_score, input_sp_tensor_low_score.dense().shape)

                    high = getattr(self, f'spconv{idx_layer}')(input_sp_tensor_high_score)
                    print(idx_layer, '- high conv shape - ', high.dense().shape, high.features.shape, high.indices.shape) 
                    print('affected non-im voxel',self.calculate_affected_voxels(input_sp_tensor_low_score, 2).shape)
                    low = getattr(self, f'subm_low{idx_layer}')(input_sp_tensor_low_score)
                    print(idx_layer, '- low conv shape - ', low.dense().shape, low.features.shape, low.indices.shape) 
                    #low = getattr(self, f'low_downsample{idx_layer}')(low)
                    low = self.sparse_stride_downsample(low, self.list_enc_stride[idx_layer])
                    print(idx_layer, '- low down shape - ', low.dense().shape, low.features.shape, low.indices.shape) 
                    x = self.concat(high, low)

            else :
                x = getattr(self, f'spconv{idx_layer}')(x)

            x = x.replace_feature(getattr(self, f'bn{idx_layer}')(x.features))
            x = x.replace_feature(self.relu(x.features))
            temp_D_time = time.time()
            #print(idx_layer, '- 1st spconv time - ', temp_D_time - temp_C_time)
            print(idx_layer, '- 1st spconv shape - ', x.dense().shape, x.features.shape, x.indices.shape) #[691200, 64]
            print(idx_layer, '- 1st spconv weight density - ', torch.count_nonzero(getattr(self, f'spconv{idx_layer}').weight) / getattr(self, f'spconv{idx_layer}').weight.numel())
            print(idx_layer, '- 0st subm weight density - ', torch.count_nonzero(getattr(self, f'subm_low{idx_layer}').weight) / getattr(self, f'subm_low{idx_layer}').weight.numel())
            torch.set_printoptions(threshold=torch.inf)  # Prevents truncation
            try:
                data_dict = torch.load(f'/root/share/sp_data_3d_spconv_{idx_layer}.pt')
                sp_indices_list = list(data_dict.get('sp_indices', []))
                sp_values_list = list(data_dict.get('sp_features', []))
                spatial_shapes = list(data_dict.get('spatial_shapes', []))   
            except FileNotFoundError:
                sp_indices_list = []
                sp_values_list = []
                spatial_shapes = []

            # Append current data
            sp_indices_list.append(x.indices.cpu())
            sp_values_list.append(x.features.cpu())
            spatial_shapes.append(x.spatial_shape)

            # Save to new dictionary
            data_dict = {
                'sp_indices': sp_indices_list,
                'sp_features': sp_values_list,
                'spatial_shapes': spatial_shapes
            }

            # Save the dictionary to file
            torch.save(data_dict, f'/root/share/sp_data_3d_spconv_{idx_layer}.pt')

            if self.prune_layer_subm[idx_layer] : 
                input_sp_tensor_high_score, input_sp_tensor_low_score  = self.prune_features(x, idx_layer, self.z_score_subm[idx_layer]) 
                if input_sp_tensor_low_score is None:
                    print(f"Layer {idx_layer}: Skipping further processing for low-score voxels.")
                    high = getattr(self, f'subm{idx_layer}a')(input_sp_tensor_high_score)
                    print(idx_layer, '- high subm shape - ', high.dense().shape, high.features.shape, high.indices.shape) 
            
                    x = high
                    
                else:          
                    print('after prune high', input_sp_tensor_high_score, input_sp_tensor_high_score.dense().shape)
                    print('after prune low', input_sp_tensor_low_score, input_sp_tensor_low_score.dense().shape)

                    high = getattr(self, f'subm{idx_layer}a')(input_sp_tensor_high_score)
                    print(idx_layer, '- high subm shape - ', high.dense().shape, high.features.shape, high.indices.shape) 
                    x = self.concat(high, input_sp_tensor_low_score)

            else :
                x = getattr(self, f'subm{idx_layer}a')(x)

            x = x.replace_feature(getattr(self, f'bn{idx_layer}a')(x.features))
            x = x.replace_feature(self.relu(x.features))

            temp_E_time = time.time()
            #print(idx_layer, '- 1st subm time - ', temp_E_time - temp_D_time)
            print(idx_layer, '- 1st subm shape - ', x.dense().shape, x.features.shape, x.indices.shape) 
            print(idx_layer, '- 1st subm weight density - ', torch.count_nonzero(getattr(self, f'subm{idx_layer}a').weight) / getattr(self, f'subm{idx_layer}a').weight.numel())
            try:
                data_dict = torch.load(f'/root/share/sp_data_3d_1st_subm_{idx_layer}.pt')
                sp_indices_list = list(data_dict.get('sp_indices', []))
                sp_values_list = list(data_dict.get('sp_features', []))
                spatial_shapes = list(data_dict.get('spatial_shapes', []))                   
            except FileNotFoundError:
                sp_indices_list = []
                sp_values_list = []
                spatial_shapes = []

            # Append current data
            sp_indices_list.append(x.indices.cpu())
            sp_values_list.append(x.features.cpu())
            spatial_shapes.append(x.spatial_shape)

            # Save to new dictionary
            data_dict = {
                'sp_indices': sp_indices_list,
                'sp_features': sp_values_list,
                'spatial_shapes': spatial_shapes
            }

            # Save the dictionary to file
            torch.save(data_dict, f'/root/share/sp_data_3d_1st_subm_{idx_layer}.pt')

            if self.prune_layer_subm[idx_layer] : 
                input_sp_tensor_high_score, input_sp_tensor_low_score  = self.prune_features(x, idx_layer, self.z_score_subm[idx_layer]) 
                if input_sp_tensor_low_score is None:
                    print(f"Layer {idx_layer}: Skipping further processing for low-score voxels.")
                    high = getattr(self, f'subm{idx_layer}b')(input_sp_tensor_high_score)
                    print(idx_layer, '- high subm shape - ', high.dense().shape, high.features.shape, high.indices.shape) 
            
                    x = high
                    
                else:          
                    print('after prune high', input_sp_tensor_high_score, input_sp_tensor_high_score.dense().shape)
                    print('after prune low', input_sp_tensor_low_score, input_sp_tensor_low_score.dense().shape)

                    high = getattr(self, f'subm{idx_layer}b')(input_sp_tensor_high_score)
                    print(idx_layer, '- high subm shape - ', high.dense().shape, high.features.shape, high.indices.shape) 
                    x = self.concat(high, input_sp_tensor_low_score)

            else :
                x = getattr(self, f'subm{idx_layer}b')(x)


            x = getattr(self, f'subm{idx_layer}b')(x)
            submb = getattr(self, f'subm{idx_layer}b')
            x = x.replace_feature(getattr(self, f'bn{idx_layer}b')(x.features))
            x = x.replace_feature(self.relu(x.features))
            temp_F_time = time.time()
            #print(idx_layer, '- 2nd subm time - ', temp_F_time - temp_E_time)
            print(idx_layer, '- 2nd subm shape - ', x.dense().shape, x.features.shape, x.indices.shape) 
            print(idx_layer, '- 2nd subm weight density - ', torch.count_nonzero(getattr(self, f'subm{idx_layer}b').weight) / getattr(self, f'subm{idx_layer}b').weight.numel())
            try:
                data_dict = torch.load(f'/root/share/sp_data_3d_2nd_subm_{idx_layer}.pt')
                sp_indices_list = list(data_dict.get('sp_indices', []))
                sp_values_list = list(data_dict.get('sp_features', []))
                spatial_shapes = list(data_dict.get('spatial_shapes', []))                   
            except FileNotFoundError:
                sp_indices_list = []
                sp_values_list = []
                spatial_shapes = []

            # Append current data
            sp_indices_list.append(x.indices.cpu())
            sp_values_list.append(x.features.cpu())
            spatial_shapes.append(x.spatial_shape)

            # Save to new dictionary
            data_dict = {
                'sp_indices': sp_indices_list,
                'sp_features': sp_values_list,
                'spatial_shapes': spatial_shapes
                
            }

            # Save the dictionary to file
            torch.save(data_dict, f'/root/share/sp_data_3d_2nd_subm_{idx_layer}.pt')


            temp_G_time = time.time()
            if self.is_z_embed: #skip
                bev_dense = getattr(self, f'chzcat{idx_layer}')(x.dense())
                bev_dense = getattr(self, f'convtrans2d{idx_layer}')(bev_dense)
            else:
                bev_sp = getattr(self, f'toBEV{idx_layer}')(x)
                bev_sp = bev_sp.replace_feature(getattr(self, f'bnBEV{idx_layer}')(bev_sp.features))
                bev_sp = bev_sp.replace_feature(self.relu(bev_sp.features))
                temp_A_time = time.time()
                #print(idx_layer, '- spconv for toBEV time- ', temp_A_time - temp_G_time)
                print(idx_layer, '- spconv for toBEV shape - ', bev_sp.dense().shape, bev_sp.features.shape) 
                   
                try:
                    data_dict = torch.load(f'/root/share/sp_data_2d_{idx_layer}.pt')
                    sp_indices_list = list(data_dict.get('sp_indices', []))
                    sp_values_list = list(data_dict.get('sp_features', []))
                    spatial_shapes = list(data_dict.get('spatial_shapes', []))                       
                except FileNotFoundError:
                    sp_indices_list = []
                    sp_values_list = []
                    spatial_shapes = []

                # Append current data
                sp_indices_list.append(bev_sp.indices.cpu())
                sp_values_list.append(bev_sp.features.cpu())
                spatial_shapes.append(x.spatial_shape)
                
                # Save to new dictionary
                data_dict = {
                    'sp_indices': sp_indices_list,
                    'sp_features': sp_values_list,
                    'spatial_shapes': spatial_shapes                     
                }

                # Save the dictionary to file
                torch.save(data_dict, f'/root/share/sp_data_2d_{idx_layer}.pt')



                # B, C, 1, Y/st, X/st -> B, C, Y, X
                #print(getattr(self, f'convtrans2d{idx_layer}'))
                bev_dense = getattr(self, f'convtrans2d{idx_layer}')(bev_sp.dense().squeeze(2))
                temp_B_time = time.time()
                #print(idx_layer, '- convtrans2d time - ', temp_B_time - temp_A_time)
                print(idx_layer, '- convtrans2d shape - ', bev_dense.shape) 
                print(idx_layer, '- convtrans2d weight density - ', torch.count_nonzero(getattr(self, f'convtrans2d{idx_layer}').weight) / getattr(self, f'convtrans2d{idx_layer}').weight.numel())


            bev_dense = getattr(self, f'bnt{idx_layer}')(bev_dense)
            bev_dense = self.relu(bev_dense)
            #print('final', bev_dense.shape)

            list_bev_features.append(bev_dense)      
        bev_features = torch.cat(list_bev_features, dim = 1)
        #print(bev_features.shape)
        dict_item['bev_feat'] = bev_features # B, C, Y, X
        end_time = time.time() 
        duration = end_time - start_time
        print('backbone - {:.5f} s.'.format(duration))        

        return dict_item

