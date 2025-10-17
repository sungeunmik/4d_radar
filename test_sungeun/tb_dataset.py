
import os
import os.path as osp 
import sys 

import torch
import numpy as np
import open3d as o3d 

from torch.utils.data import Dataset
from scipy.io import loadmat # from matlab
from glob import glob
from tqdm import tqdm

for idx in [1, 5]: 
    for radar_idx in range(1, 5):
        string_idx = str(idx)
        string_radar_idx = str(radar_idx)
        radar_zyx_cube = os.path.join('/root/share/kradar_dataset', string_idx, 'radar_zyx_cube', 'cube_0000'+string_radar_idx+'.mat')
        print('filename : ', radar_zyx_cube)
        #print('load - Radar_zyx_cube : ', loadmat(radar_zyx_cube))
        #print('radar_zyx_cube.size', loadmat(radar_zyx_cube).size())
        #print('load - Radar_zyx_cube[arr_zyx] 1st: ', loadmat(radar_zyx_cube)['arr_zyx'])
        print('radar_zyx_cube[arr_zyx].size', loadmat(radar_zyx_cube)['arr_zyx'].shape)


        arr_cube = np.flip(loadmat(radar_zyx_cube)['arr_zyx'], axis=0) # z-axis is flipped
        #print('load - Radar_zyx_cube[arr_zyx] 2nd: ', arr_cube)
        print('max value of arr_cube : ', np.max(arr_cube), np.min(arr_cube))

        arr_cube /= 1e+13
        #print('load - Radar_zyx_cube[arr_zyx] 3rd: ', arr_cube)
        print('arr_cube.size', arr_cube.shape)
  
        grid_size = 0.4

        quantile_rate = 0.9

        arr_z_cb = np.arange(-30, 30, grid_size)
        arr_y_cb = np.arange(-80, 80, grid_size)
        arr_x_cb = np.arange(0, 100, grid_size)
        z_min = np.min(arr_z_cb)
        y_min = np.min(arr_y_cb)
        x_min = np.min(arr_x_cb)
  
        z_ind, y_ind, x_ind = np.where(arr_cube > np.quantile(arr_cube, quantile_rate)) #quantile_rate 0.9 - only 10% of data remains
        print(np.quantile(arr_cube, quantile_rate))
        power_val = arr_cube[z_ind, y_ind, x_ind]
        z_pc_coord = ((z_min + z_ind * grid_size) - grid_size / 2)
        y_pc_coord = ((y_min + y_ind * grid_size) - grid_size / 2)
        x_pc_coord = ((x_min + x_ind * grid_size) - grid_size / 2)
        print('power_val: ',power_val)
        print('power_val: ',power_val)
        print('power_val.size()', power_val.shape)
        #print('power_val', power_val.element_size(), power_val.dtype)
        print('power_val', power_val.dtype)
       
        print('x_coord', x_pc_coord.dtype)


        sparse_rdr_cube = np.stack((x_pc_coord, y_pc_coord, z_pc_coord, power_val), axis=-1) # N, 4
        print('sparse_rdr_cube.shape before roi :', sparse_rdr_cube.shape)
        print(sparse_rdr_cube)


        roi_mask = (
            (sparse_rdr_cube[:, 0] > 0) & (sparse_rdr_cube[:, 0] < 72) &
            (sparse_rdr_cube[:, 1] > -16) & (sparse_rdr_cube[:, 1] < 16) &
            (sparse_rdr_cube[:, 2] > -2) & (sparse_rdr_cube[:, 2] < 7.6))

        sparse_rdr_cube = sparse_rdr_cube[roi_mask]
        print('sparse_rdr_cube.shape  after roi :', sparse_rdr_cube.shape)
        
        

