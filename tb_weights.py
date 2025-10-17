import torch
from models.skeletons import build_skeleton
from utils.util_config import cfg, cfg_from_yaml_file

PATH_CONFIG = './configs/cfg_RTNH_wide.yml'

cfg2 = cfg_from_yaml_file(PATH_CONFIG, cfg)

network = build_skeleton(cfg2)

# Load the dictionary from the file
pt_dict_model = torch.load('/root/k_radar/K-Radar/logs/exp_github_baseline_revise_label_v3_single_class_v3/models/model_best.pt')
network.load_state_dict(pt_dict_model, strict= False) 


layers = [
    "subm_prune0", "subm0a", "subm0b", "convtrans2d0",
    "subm_prune1", "subm1a", "subm1b", "convtrans2d1",
    "subm_prune2", "subm2a", "subm2b", "convtrans2d2"
]

for layer_name in layers:
    layer = getattr(network.backbone, layer_name)  # Get the layer dynamically
    weights = layer.weight.data  # Extract weights
    
    min_val = weights.min().item()
    max_val = weights.max().item()
    
    print(f"Layer: network.backbone.{layer_name}, Min: {min_val}, Max: {max_val}")
'''
for i in range(127):
    for j in range(127):
        print('out - ', i, 'in - ', j)
        print(network.backbone.spconv2.weight[i,:,:,:,j])
'''







'''
tensor_shape = torch.tensor([24, 80, 180])
block_size = torch.tensor([12, 40, 90])

# Calculate the density of each block
for i in range(2):
    for j in range(2):
        for k in range (2):
            # Starting coordinate of the block
            start_coord = torch.tensor([i * block_size[0], j * block_size[1], k * block_size[2]])
        
            # Ending coordinate of the block
            end_coord = start_coord + block_size
        
            # Find indices that lie within the current block range
            mask = (sp_indices[:,1] >= start_coord[0]) & (sp_indices[:,1] < end_coord[0]) & \
                    (sp_indices[:,2] >= start_coord[1]) & (sp_indices[:,2] < end_coord[1]) & \
                    (sp_indices[:,3] >= start_coord[2]) & (sp_indices[:,3] < end_coord[2])
        
            # Select the indices that are within the block range
            block_indices = sp_indices[mask]
        
            # Calculate the density
            print(block_indices.shape)
            num_nonzero = block_indices.shape[0]  # Number of non-zero elements in the block
            print(num_nonzero)
            total_elements = torch.prod(block_size).item()  # Total number of elements in the block
            print(total_elements)
            density = num_nonzero / total_elements * 100
            print(f"Density of block ({i}, {j} {k}):", density)
#print('density', torch.count_nonzero(sp_features[0]) / sp_features[0].numel())
'''


