'''
* Copyright (c) AVELab, KAIST. All rights reserved.
* author: Donghee Paek & Kevin Tirta Wijaya, AVELab, KAIST
* e-mail: donghee.paek@kaist.ac.kr, kevin.tirta@kaist.ac.kr
'''

import os
import torch
os.environ['CUDA_VISIBLE_DEVICES']= '0'
#device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

from pipelines.pipeline_detection_v1_2 import PipelineDetection_v1_2

PATH_CONFIG = './configs/cfg_RTNH_fine_wide.yml'

if __name__ == '__main__':


    #import argparse
    #parser = agrparse.ArgumentParser(description='ELGrapthSAGE Training')
    torch.cuda.empty_cache()  
    
    pline = PipelineDetection_v1_2(path_cfg=PATH_CONFIG, mode='train')

    ### Save this file for checking ###
    import shutil
    shutil.copy2(os.path.realpath(__file__), os.path.join(pline.path_log, 'executed_code.txt'))
    ### Save this file for checking ###

    pline.calculate_sparsity()
    print('start validation')
    # conditional evaluation for last epoch
    #pline.validate_kitti_conditional(list_conf_thr=[0.3], is_subset=False, is_print_memory=False)
