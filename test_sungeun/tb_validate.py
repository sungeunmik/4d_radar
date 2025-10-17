
import os
import torch
#os.environ['CUDA_VISIBLE_DEVICES']= '0'
#device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
#torch.cuda.set_per_process_memory_fraction(0.5, device)

from pipelines.pipeline_detection_v1_0 import PipelineDetection_v1_0

PATH_CONFIG = './configs/cfg_RTNH_wide.yml'

if __name__ == '__main__':
    pline = PipelineDetection_v1_0(path_cfg=PATH_CONFIG, mode='train')

    ### Save this file for checking ###
    import shutil
    shutil.copy2(os.path.realpath(__file__), os.path.join(pline.path_log, 'executed_code.txt'))
    ### Save this file for checking ###

    # conditional evaluation for last epoch
    pline.validate_kitti_conditional_after(list_conf_thr=[0.3], is_subset=False, is_print_memory=False)
