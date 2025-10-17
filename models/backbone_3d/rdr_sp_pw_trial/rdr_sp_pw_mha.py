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

import torch
import torch.nn as nn

class VerticalEncoding(nn.Module):
    def __init__(self, channels, num_heads, ffn_hidden_dim):
        """
        VerticalEncoding module with Multi-Head Attention, Feed-Forward Network (FFN), and MLP layers.
        
        Args:
            channels (int): Number of feature channels.
            num_heads (int): Number of attention heads.
            ffn_hidden_dim (int): Hidden dimension for the Feed-Forward Network (FFN).
        """
        super(VerticalEncoding, self).__init__()
        # Multi-Head Attention
        self.mha = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)
        
        # Learnable query vector
        self.query = nn.Parameter(torch.randn(1, 1, channels))  # [1, 1, C]
        nn.init.xavier_uniform_(self.query)  # Xavier initialization for query vector

        # Feed-Forward Network (FFN)
        self.ffn = nn.Sequential(
            nn.Linear(channels, ffn_hidden_dim),
            nn.ReLU(),
            nn.Linear(ffn_hidden_dim, channels)
        )

        # MLP for further feature transformation
        self.mlp = nn.Sequential(
            nn.Linear(channels, ffn_hidden_dim),
            nn.ReLU(),
            nn.Linear(ffn_hidden_dim, channels)
        )

        # Layer normalization
        self.layer_norm1 = nn.LayerNorm(channels)
        self.layer_norm2 = nn.LayerNorm(channels)

    def forward(self, dense_features):
        """
        Forward pass for VerticalEncoding.

        Args:
            dense_features (torch.Tensor): Input tensor of shape [B, C, Z, Y, X].

        Returns:
            torch.Tensor: Output tensor with shape [B, C, Y, X].
        """
        # Reshape dense_features for MHA input
        B, C, Z, Y, X = dense_features.shape  # [B, C, Z, Y, X]
        dense_features = dense_features.permute(0, 3, 4, 1, 2).reshape(-1, Z, C)  # [B * Y * X, Z, C]

        # Expand learnable query vector for all spatial positions
        vertical_query = self.query.expand(dense_features.size(0), -1, -1)  # [B * Y * X, 1, C]

        # Apply Multi-Head Attention (MHA)
        attended_features, _ = self.mha(vertical_query, dense_features, dense_features)  # [B * Y * X, 1, C]
        attended_features = attended_features.squeeze(1)  # [B * Y * X, C]

        # Add residual connection and normalize
        attended_features = self.layer_norm1(attended_features + dense_features.mean(dim=1))

        # Pass through Feed-Forward Network (FFN)
        ffn_output = self.ffn(attended_features)

        # Add residual connection and normalize again
        output = self.layer_norm2(ffn_output + attended_features)

        # Optional: Pass through MLP for further feature transformation
        output = self.mlp(output)

        # Reshape back to BEV dimensions
        output = output.view(B, Y, X, C).permute(0, 3, 1, 2)  # [B, C, Y, X]
        return output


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
        
        self.z_score = [0.9, 1.28, 1.28]  # Pruning threshold
        self.min_voxel = [10, 5000, 5000]        
        self.prune_layer = [False, False, False]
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
        list_bev_resolution = [24, 12, 6]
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
                temp_res = list_bev_resolution[idx_bev]
                z_kernel_size = int(z_shape/(2**idx_bev))
                setattr(self, f'toBEV_ve{idx_bev}', \
                    VerticalEncoding(channels=temp_enc_ch, num_heads=2, ffn_hidden_dim=32))
                setattr(self, f'bnBEV{idx_bev}', \
                    nn.BatchNorm2d(temp_enc_ch))

                setattr(self, f'convtrans2d{idx_bev}', \
                    nn.ConvTranspose2d(in_channels=temp_enc_ch, out_channels=temp_out_channel, \
                        kernel_size=list_bev_kernel[idx_bev], stride=list_bev_stride[idx_bev],  padding=list_bev_padding[idx_bev]))
                setattr(self, f'bnt{idx_bev}', nn.BatchNorm2d(temp_out_channel))
        
        # activation
        self.relu = nn.ReLU()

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
        print('sungeun_test', input_sp_tensor) #[691200, 32]
        #print('sungeun_test', input_sp_tensor.dense().shape) #[8, 32, 24, 80, 180]
        
        print('check density', torch.count_nonzero(input_sp_tensor.features) / input_sp_tensor.features.numel())
        #print(input_sp_tensor.features.element_size(), input_sp_tensor.features.dtype) #4 torch.float32


        #print('check density', torch.count_nonzero(input_sp_tensor.features) / input_sp_tensor.features.numel())
        x = self.input_conv(input_sp_tensor)

        print('common spconv shape', x.dense().shape, x.features.shape) #[691200, 64]
        print('common spconv input density', torch.count_nonzero(x.features) / x.features.numel())
        print('common spconv weight density', torch.count_nonzero(self.input_conv.weight) / self.input_conv.weight.numel())
        temp_B_time = time.time() 
        print('common spconv time -', temp_B_time - temp_A_time)
        
        #print(x.dense().shape) # torch.Size([8, 64, 24, 80, 180]) - batch, channel size, z, y, x

        print('common spconv density', torch.count_nonzero(x.features) / x.features.numel())        
        list_bev_features = []

        for idx_layer in range(self.num_layer): # 0, 1, 2
            temp_C_time = time.time()
            x = getattr(self, f'spconv{idx_layer}')(x)
            x = x.replace_feature(getattr(self, f'bn{idx_layer}')(x.features))
            x = x.replace_feature(self.relu(x.features))
            temp_D_time = time.time()
            print(idx_layer, '- 1st spconv time - ', temp_D_time - temp_C_time)
            print(idx_layer, '- 1st spconv shape - ', x.dense().shape, x.features.shape, x.indices.shape) #[691200, 64]
            print(idx_layer, '- 1st spconv density - ', torch.count_nonzero(x.features) / x.features.numel()) #62524889
            print(idx_layer, '- 1st spconv weight density - ', torch.count_nonzero(getattr(self, f'spconv{idx_layer}').weight) / getattr(self, f'spconv{idx_layer}').weight.numel())
            #print(getattr(self, f'spconv{idx_layer}').weight.shape)


            x = getattr(self, f'subm{idx_layer}a')(x)
            subma = getattr(self, f'subm{idx_layer}a')
            x = x.replace_feature(getattr(self, f'bn{idx_layer}a')(x.features))
            x = x.replace_feature(self.relu(x.features))

            temp_E_time = time.time()
            print(idx_layer, '- 1st subm time - ', temp_E_time - temp_D_time)
            print(idx_layer, '- 1st subm shape - ', x.dense().shape, x.features.shape, x.indices.shape) 
            print(idx_layer, '- 1st subm density - ', torch.count_nonzero(x.features) / x.features.numel()) #62450232
            print(idx_layer, '- 1st subm weight density - ', torch.count_nonzero(getattr(self, f'subm{idx_layer}a').weight) / getattr(self, f'subm{idx_layer}a').weight.numel())

            x = getattr(self, f'subm{idx_layer}b')(x)
            submb = getattr(self, f'subm{idx_layer}b')
            x = x.replace_feature(getattr(self, f'bn{idx_layer}b')(x.features))
            x = x.replace_feature(self.relu(x.features))
            temp_F_time = time.time()
            print(idx_layer, '- 2nd subm time - ', temp_F_time - temp_E_time)
            print(idx_layer, '- 2nd subm shape - ', x.dense().shape, x.features.shape, x.indices.shape) 
            print(idx_layer, '- 2nd subm density - ', torch.count_nonzero(x.features) / x.features.numel()) #62450232
            print(idx_layer, '- 2nd subm weight density - ', torch.count_nonzero(getattr(self, f'subm{idx_layer}b').weight) / getattr(self, f'subm{idx_layer}b').weight.numel())



            if self.is_z_embed: #skip
                bev_dense = getattr(self, f'chzcat{idx_layer}')(x.dense())
                bev_dense = getattr(self, f'convtrans2d{idx_layer}')(bev_dense)
            else:
                bev_sp = getattr(self, f'toBEV_ve{idx_layer}')(x.dense())
                bev_sp = getattr(self, f'bnBEV{idx_layer}')(bev_sp)
                bev_sp = self.relu(bev_sp)
                temp_A_time = time.time()
                print(idx_layer, '- spconv for toBEV time- ', temp_A_time - temp_F_time)
                print(idx_layer, '- spconv for toBEV shape - ', bev_sp.shape) 
                print(idx_layer, '- spconv for toBEV density - ', torch.count_nonzero(bev_sp) / bev_sp.numel()) 
                
                # B, C, 1, Y/st, X/st -> B, C, Y, X
                bev_dense = getattr(self, f'convtrans2d{idx_layer}')(bev_sp.squeeze(2))
                temp_B_time = time.time()
                print(idx_layer, '- convtrans2d time - ', temp_B_time - temp_A_time)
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
