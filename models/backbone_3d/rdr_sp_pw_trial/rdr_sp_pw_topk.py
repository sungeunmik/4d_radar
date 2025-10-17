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
        list_enc_stride  = cfg_model.BACKBONE.ENCODING.STRIDE # STRIDE:  [1, 2, 2]
        
        self.threshold = [0.9, 0.1, 0.1]  # Pruning threshold
        self.min_voxel = [10, 5000, 5000]
        self.threshold_trans = [0.5 0.5 0.5]
        self.prune_layer = [False, True, True]
        self.prune_layer_trans = [False, False, True]
        self.prune_option = 0 #3
        # 1x1 conv / 4->ENCODING.CHANNEL[0]
        self.input_conv = spconv.SparseConv3d(
            in_channels=input_dim, out_channels=list_enc_channel[0],
            kernel_size=1, stride=1, padding=0, dilation=1, indice_key = 'sp0') 
        self.input_conv_low = spconv.SubMConv3d(
            in_channels=input_dim, out_channels=list_enc_channel[0],
            kernel_size=1, stride=1, padding=0, dilation=1, indice_key = 'sp0_low') 
        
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
                spconv.SparseConv3d(in_channels=temp_in_ch, out_channels=temp_ch, kernel_size=3, \
                    stride=list_enc_stride[idx_enc], padding=temp_pd, dilation=1, indice_key=f'sp{idx_enc}'))
            setattr(self, f'subm_low{idx_enc}', \
                spconv.SubMConv3d(in_channels=temp_in_ch, out_channels=temp_ch, kernel_size=3, \
                    stride=list_enc_stride[idx_enc], padding=temp_pd, dilation=1, indice_key=f'spm_low{idx_enc}'))
            setattr(self, f'low_downsample{idx_enc}', \
                spconv.SparseMaxPool3d(kernel_size=list_enc_stride[idx_enc], stride=list_enc_stride[idx_enc], indice_key=f'low_down{idx_enc}'))

            setattr(self, f'bn{idx_enc}', nn.BatchNorm1d(temp_ch))
            setattr(self, f'subm{idx_enc}a', \
                spconv.SubMConv3d(in_channels=temp_ch, out_channels=temp_ch, kernel_size=3, stride=1, padding=0, dilation=1, indice_key=f'subm{idx_enc}'))
            setattr(self, f'bn{idx_enc}a', nn.BatchNorm1d(temp_ch))
            setattr(self, f'subm{idx_enc}b', \
                spconv.SubMConv3d(in_channels=temp_ch, out_channels=temp_ch, kernel_size=3, stride=1, padding=0, dilation=1, indice_key=f'subm{idx_enc}'))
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
                    spconv.SparseConv3d(in_channels=temp_enc_ch, \
                        out_channels=temp_enc_ch, kernel_size=(z_kernel_size, 1, 1)))
                setattr(self, f'bnBEV{idx_bev}', \
                    nn.BatchNorm1d(temp_enc_ch))
                setattr(self, f'convtrans2d{idx_bev}', \
                    nn.ConvTranspose2d(in_channels=temp_enc_ch, out_channels=temp_out_channel, \
                        kernel_size=list_bev_kernel[idx_bev], stride=list_bev_stride[idx_bev],  padding=list_bev_padding[idx_bev]))
                setattr(self, f'bnt{idx_bev}', nn.BatchNorm2d(temp_out_channel))
        
        # activation
        self.relu = nn.ReLU()

 
    def sigmoid(self, x):
        y = torch.clamp(x.sigmoid(), min=1e-4, max=1 - 1e-4)
        return y

    def prune_features_topk(self, input_sp_tensor, idx_layer):
        
        features = input_sp_tensor.features  # Shape: [N, C]
        voxel_importance = torch.abs(features).sum(dim=1) / features.shape[1]  # Mean of absolute values
        voxel_importance = torch.sigmoid(voxel_importance)  # Apply sigmoid for normalization
        
        num_voxels = voxel_importance.shape[0]  # N
        #if num_voxels <= self.threshold[idx_layer]:
        #    print(f"Layer {idx_layer}: Number of voxels ({num_voxels}) is less than or equal to the threshold ({self.threshold[idx_layer]}). Skipping pruning.")
        #    return input_sp_tensor, None  # Return input tensor unchanged and None for low scores

        # Step 2: Sort importance scores and determine the top-k threshold
        print(self.threshold[idx_layer]) 
        k = int(self.threshold[idx_layer] * num_voxels)  # Number of top-k voxels to keep
        topk_values, topk_indices = torch.topk(voxel_importance, k, largest=True, sorted=False)  # Top-k indices

        # Create masks for high-score and low-score voxels
        high_score_mask = torch.zeros_like(voxel_importance, dtype=torch.bool)
        high_score_mask[topk_indices] = True  # Mark top-k indices as high-score voxels
        low_score_mask = ~high_score_mask  # Logical NOT for low-score voxels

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

    def prune_features_thres(self, input_sp_tensor, idx_layer):
        
        features = input_sp_tensor.features  # Shape: [N, C]
        voxel_importance = torch.abs(features).sum(dim=1) / features.shape[1]  # Mean of absolute values
        voxel_importance = torch.sigmoid(voxel_importance)  # Apply sigmoid for normalization
        

        # Step 2: Sort importance scores and determine the top-k threshold
        print(self.threshold[idx_layer]) 

        high_score_mask = voxel_importance > self.threshold[idx_layer]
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

    def prune_features(self, input_sp_tensor, idx_layer):
        features = input_sp_tensor.features  # Shape: [N, C]
        indices = input_sp_tensor.indices  # Shape: [N, D]
        batch_size = input_sp_tensor.batch_size
        spatial_shape = input_sp_tensor.spatial_shape
        min_active_voxels = self.min_voxel[idx_layer]

        high_features_list = []
        high_indices_list = []
        low_features_list = []
        low_indices_list = []

        print(self.threshold[idx_layer]) 
        
        for batch_idx in range(batch_size):
            batch_mask = indices[:, 0] == batch_idx
            batch_features = features[batch_mask]
            batch_indices = indices[batch_mask]
            voxel_importance = torch.abs(batch_features).sum(dim=1) / batch_features.shape[1]
            voxel_importance = torch.sigmoid(voxel_importance)
            num_voxels = voxel_importance.shape[0]

            if num_voxels == 0:
                print(f"Warning: No voxels in batch {batch_idx} at layer {idx_layer}")
                continue

            if num_voxels < min_active_voxels:
                print(f"Batch {batch_idx}: Active voxels ({num_voxels}) are less than the minimum ({min_active_voxels}). All voxels will be high_score.")
                high_features_list.append(batch_features)
                high_indices_list.append(batch_indices)
                continue

            k = int(self.threshold[idx_layer] * num_voxels)
            topk_values, topk_indices = torch.topk(voxel_importance, k, largest=True, sorted=False)

            high_score_mask = torch.zeros_like(voxel_importance, dtype=torch.bool)
            high_score_mask[topk_indices] = True
            low_score_mask = ~high_score_mask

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

    def concat(self, high_features_processed, low_features_processed, remove_repeat=False):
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
        start_time = time.time()  
        sparse_features, sparse_indices = dict_item['sp_features'], dict_item['sp_indices']

        input_sp_tensor = spconv.SparseConvTensor(
            features=sparse_features,
            indices=sparse_indices.int(),
            spatial_shape=self.spatial_shape,
            batch_size=dict_item['batch_size']
        )
        temp_A_time = time.time() 
        print('before prune', input_sp_tensor) #[691200, 32] 

        #input_sp_tensor_high_score, input_sp_tensor_low_score  = self.prune_features(input_sp_tensor)  
        #print('after prune high', input_sp_tensor_high_score)
        #print('after prune low', input_sp_tensor_low_score)

        x = self.input_conv(input_sp_tensor)
        print('common spconv shape', x.dense().shape, x.features.shape) #[691200, 64]
        print('common spconv weight density', torch.count_nonzero(self.input_conv.weight) / self.input_conv.weight.numel())
        

        temp_B_time = time.time() 
        #print('common spconv time', temp_B_time - temp_A_time)  
        print('common spconv density', torch.count_nonzero(x.features) / x.features.numel())        
        list_bev_features = []
        for idx_layer in range(self.num_layer): # 0, 1, 2
            temp_C_time = time.time()
            if self.prune_layer[idx_layer] : 

                if self.prune_option == 0: # low prune goes through submanifold
                    input_sp_tensor_high_score, input_sp_tensor_low_score  = self.prune_features(x, idx_layer) 
                    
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
                    
                        low = getattr(self, f'subm_low{idx_layer}')(input_sp_tensor_low_score)
                        print(idx_layer, '- low conv shape - ', low.dense().shape, low.features.shape, low.indices.shape) 
                        low = getattr(self, f'low_downsample{idx_layer}')(low)
                        print(idx_layer, '- low down shape - ', low.dense().shape, low.features.shape, low.indices.shape) 
                        x = self.concat(high, low)

                elif self.prune_option == 1: # low prune just concat -- impossible
                    input_sp_tensor_high_score, input_sp_tensor_low_score  = self.prune_features(x, idx_layer)  
                    print('after prune high', input_sp_tensor_high_score, input_sp_tensor_high_score.dense().shape)
                    print('after prune low', input_sp_tensor_low_score, input_sp_tensor_low_score.dense().shape)

                    high = getattr(self, f'spconv{idx_layer}')(input_sp_tensor_high_score)
                    print(idx_layer, '- high conv shape - ', high.dense().shape, high.features.shape, high.indices.shape) 

                    low = input_sp_tensor_low_score
                    print(idx_layer, '- low conv shape - ', low.dense().shape, low.features.shape, low.indices.shape) 
                    low = getattr(self, f'low_downsample{idx_layer}')(low)
                    print(idx_layer, '- low down shape - ', low.dense().shape, low.features.shape, low.indices.shape)                     
                    x = self.concat(high, low)

                elif self.prune_option == 2: # low prune is just gone.
                    input_sp_tensor_high_score, input_sp_tensor_low_score  = self.prune_features(x, idx_layer)  
                    print('after prune high', input_sp_tensor_high_score, input_sp_tensor_high_score.dense().shape)
                    print('after prune low', input_sp_tensor_low_score, input_sp_tensor_low_score.dense().shape)

                    high = getattr(self, f'spconv{idx_layer}')(input_sp_tensor_high_score)
                    print(idx_layer, '- high conv shape - ', high.dense().shape, high.features.shape, high.indices.shape) 
                
                    x = high
                elif self.prune_option ==3: # spconv is gone
                    input_sp_tensor_high_score, input_sp_tensor_low_score  = self.prune_features(x, idx_layer)  
                    print('after prune high', input_sp_tensor_high_score, input_sp_tensor_high_score.dense().shape)
                    print('after prune low', input_sp_tensor_low_score, input_sp_tensor_low_score.dense().shape)
 
                    low = getattr(self, f'subm_low{idx_layer}')(input_sp_tensor_high_score)
                    print(idx_layer, '- high subm conv shape - ', low.dense().shape, low.features.shape, low.indices.shape) 
                    low = getattr(self, f'low_downsample{idx_layer}')(low)
                    print(idx_layer, '- low down shape - ', low.dense().shape, low.features.shape, low.indices.shape) 
                    x = low
                    

            else :
                if self.prune_option ==3: 
                    low = getattr(self, f'subm_low{idx_layer}')(x)
                    print(idx_layer, '- high subm conv shape - ', low.dense().shape, low.features.shape, low.indices.shape) 
                    low = getattr(self, f'low_downsample{idx_layer}')(low)
                    print(idx_layer, '- low down shape - ', low.dense().shape, low.features.shape, low.indices.shape) 
                    x = low
                else :
                    x = getattr(self, f'spconv{idx_layer}')(x)

            x = x.replace_feature(getattr(self, f'bn{idx_layer}')(x.features))
            x = x.replace_feature(self.relu(x.features))
            temp_D_time = time.time()
            #print(idx_layer, '- 1st spconv time - ', temp_D_time - temp_C_time)
            print(idx_layer, '- 1st spconv shape - ', x.dense().shape, x.features.shape, x.indices.shape) #[691200, 64]
            print(idx_layer, '- 1st spconv density - ', torch.count_nonzero(x.features) / x.features.numel()) #62524889
            print(idx_layer, '- 1st spconv weight density - ', torch.count_nonzero(getattr(self, f'spconv{idx_layer}').weight) / getattr(self, f'spconv{idx_layer}').weight.numel())
            print(idx_layer, '- 0st subm weight density - ', torch.count_nonzero(getattr(self, f'subm_low{idx_layer}').weight) / getattr(self, f'subm_low{idx_layer}').weight.numel())

            #print(getattr(self, f'spconv{idx_layer}').weight.shape)


            x = getattr(self, f'subm{idx_layer}a')(x)
            subma = getattr(self, f'subm{idx_layer}a')
            x = x.replace_feature(getattr(self, f'bn{idx_layer}a')(x.features))
            x = x.replace_feature(self.relu(x.features))

            temp_E_time = time.time()
            #print(idx_layer, '- 1st subm time - ', temp_E_time - temp_D_time)
            print(idx_layer, '- 1st subm shape - ', x.dense().shape, x.features.shape, x.indices.shape) 
            print(idx_layer, '- 1st subm density - ', torch.count_nonzero(x.features) / x.features.numel()) #62450232
            print(idx_layer, '- 1st subm weight density - ', torch.count_nonzero(getattr(self, f'subm{idx_layer}a').weight) / getattr(self, f'subm{idx_layer}a').weight.numel())

            x = getattr(self, f'subm{idx_layer}b')(x)
            submb = getattr(self, f'subm{idx_layer}b')
            x = x.replace_feature(getattr(self, f'bn{idx_layer}b')(x.features))
            x = x.replace_feature(self.relu(x.features))
            temp_F_time = time.time()
            #print(idx_layer, '- 2nd subm time - ', temp_F_time - temp_E_time)
            print(idx_layer, '- 2nd subm shape - ', x.dense().shape, x.features.shape, x.indices.shape) 
            print(idx_layer, '- 2nd subm density - ', torch.count_nonzero(x.features) / x.features.numel()) #62450232
            print(idx_layer, '- 2nd subm weight density - ', torch.count_nonzero(getattr(self, f'subm{idx_layer}b').weight) / getattr(self, f'subm{idx_layer}b').weight.numel())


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
                print(idx_layer, '- spconv for toBEV density - ', torch.count_nonzero(bev_sp.features) / bev_sp.features.numel()) 
                
                # B, C, 1, Y/st, X/st -> B, C, Y, X
                #print(getattr(self, f'convtrans2d{idx_layer}'))
                bev_dense = getattr(self, f'convtrans2d{idx_layer}')(bev_sp.dense().squeeze(2))
                temp_B_time = time.time()
                #print(idx_layer, '- convtrans2d time - ', temp_B_time - temp_A_time)
                print(idx_layer, '- convtrans2d shape - ', bev_dense.shape) 
                print(idx_layer, '- convtrans2d density - ', torch.count_nonzero(bev_dense) / bev_dense.numel()) 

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
