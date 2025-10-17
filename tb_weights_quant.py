import torch
from models.skeletons import build_skeleton
from utils.util_config import cfg, cfg_from_yaml_file

PATH_CONFIG = './configs/cfg_RTNH_wide.yml'

cfg2 = cfg_from_yaml_file(PATH_CONFIG, cfg)

network = build_skeleton(cfg2)

# Load the dictionary from the file
pt_dict_model = torch.load('/root/k_radar/K-Radar/logs/exp_github_baseline_revise_label_v3_single_class_v4_all_prune_quant_4b/models/model_best.pt')
#pt_dict_model = torch.load('/root/k_radar/K-Radar/logs/exp_github_baseline_revise_label_v3_single_class_v3_all_prune_quant_4b/models/model_best.pt')
#pt_dict_model = torch.load('/root/k_radar/K-Radar/logs/exp_github_baseline_revise_label_v3_single_class_v3_wprune_1_9_v2/models/model_best.pt')

# Check if it's a dictionary containing a state_dict
if isinstance(pt_dict_model, dict):
    if 'model' in pt_dict_model:
        state_dict = pt_dict_model['model']  # Extract state_dict if wrapped in a dictionary
    else:
        state_dict = pt_dict_model  # Assume it's directly a state_dict
else:
    state_dict = pt_dict_model.state_dict()  # If it's a full model, extract state_dict

# Print all layer names
for name in state_dict.keys():
    print(name)



network.load_state_dict(pt_dict_model, strict= False) 

layers = [
    "spconv0", "subm_low0", "subm0a", "subm0b", "convtrans2d0",
    "spconv1", "subm_low1", "subm1a", "subm1b", "convtrans2d1",
    "spconv2", "subm_low2", "subm2a", "subm2b", "convtrans2d2"
]

#layers = [
#    "subm_low0", "subm0a", "subm0b", "convtrans2d0",
#    "subm_low1", "subm1a", "subm1b", "convtrans2d1",
#    "subm_low2", "subm2a", "subm2b", "convtrans2d2"
#]

for layer_name in layers:
    layer = getattr(network.backbone, layer_name)  # Get the layer dynamically

    print(f"\nLayer: {layer_name}")
    print("Parameters:")
    for name, param in layer.named_parameters():
        print(f"  {name} -> shape: {param.shape}")


    weights = layer.weight.data  # Extract weights
    wgt_alpha = layer.wgt_alpha
    act_alpha = layer.act_alpha
    
    min_val = weights.min().item()
    max_val = weights.max().item()
    
    print(f"Layer: network.backbone.{layer_name}, Min: {min_val}, Max: {max_val}")
    print(f"Layer: network.backbone.{layer_name}, Weight alpha: {wgt_alpha}, Act alpha: {act_alpha}")
    # Print a small number of weights for reference
    print(f"Sample weights from {layer_name}: {weights.flatten()[:10].tolist()}")  # Print first 10 values
    print("-" * 50)

    weight_q = layer.weight_q
    delta = layer.wgt_alpha / (2 ** 3 - 1)  # Compute scale factor based on assumption
    quantized_values = weight_q / delta  # Divide by delta to check for integer quantization
    deviations = (quantized_values - quantized_values.round()).abs().max().item()  # Max deviation from integers
    
    print(f"Layer: {layer_name}, Weight alpha: {layer.wgt_alpha}, Computed delta: {delta}")
    print(f"Sample quantized values: {quantized_values.flatten()[:10].tolist()}")
    print(f"Max deviation from integer: {deviations}")
    
    if deviations < 1e-5:
        print(f"{layer_name} is correctly quantized.")
    else:
        print(f"{layer_name} has some non-integer deviations. Check quantization.")




for i in range(64):
    for j in range(64):
        print('out - ', i, 'in - ', j)
        print(network.backbone.subm0a.weight[i,:,:,:,j])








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


