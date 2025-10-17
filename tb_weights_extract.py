import torch
from models.skeletons import build_skeleton
from utils.util_config import cfg, cfg_from_yaml_file

PATH_CONFIG = './configs/cfg_RTNH_wide.yml'

cfg2 = cfg_from_yaml_file(PATH_CONFIG, cfg)

network = build_skeleton(cfg2)

# Load the dictionary from the file
pt_dict_model = torch.load('/root/k_radar/K-Radar/logs/exp_github_baseline_revise_label_v3_single_class_v4_all_prune_quant_4b/models/model_best.pt')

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

def extract_nonzero_indices_values(weight):
    """
    Args:
        weight: Tensor of shape [out_ch, D, H, W, in_ch]
    Returns:
        indices: LongTensor [N, 5] - each row is (out_ch, z, y, x, in_ch)
        values:  Tensor [N]
    """
    nonzero_mask = weight != 0
    indices = nonzero_mask.nonzero(as_tuple=False)  # shape: [N, 5]
    values = weight[nonzero_mask]
    return indices, values

network.load_state_dict(pt_dict_model, strict= False) 

layers = [
    "spconv0", "subm_low0", "subm0a", "subm0b", "toBEV0", "convtrans2d0",
    "spconv1", "subm_low1", "subm1a", "subm1b", "toBEV1", "convtrans2d1",
    "spconv2", "subm_low2", "subm2a", "subm2b", "toBEV2", "convtrans2d2"
]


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



def extract_sparse_tensor(layer, path, bitwidth=4):

    layer_weight = layer.weight.data
    wgt_alpha = layer.wgt_alpha

    indices, values = extract_nonzero_indices_values(layer_weight)
    indices_reordered = indices[:, [0, 4, 1, 2, 3]]

    sort_key = (
        indices_reordered[:, 0] * 100000000 +
        indices_reordered[:, 1] * 1000000 +
        indices_reordered[:, 2] * 10000 +
        indices_reordered[:, 3] * 100 +
        indices_reordered[:, 4]
    )
    sorted_idx = torch.argsort(sort_key)
    indices_sorted = indices_reordered[sorted_idx]
    values_sorted = values[sorted_idx]

    coord = indices_sorted[:, 2:5] - 1
    #coord = coord - 1       
    coord_reshape = coord.view(64, 64, 3, 3).view(2, 32, 2, 32, 3, 3)[:, :, :, 0, :, :]
    values_reshape = values_sorted.view(64, 64, 3).permute(0, 2, 1).view(2, 32, 3, 2, 32)

    # Signed INT quantization
    scale_divisor = 2 ** (bitwidth - 1) - 1
    delta = wgt_alpha / scale_divisor
    values_quant = torch.round(values_reshape / delta).clamp(-scale_divisor, scale_divisor).to(torch.int8)
    print(values_quant[0,0,:,:,:])


    #print(coord_reshape[0, 0])
    torch.save({
        "indices": coord_reshape, # shape: 2,32,2,3,3
        "values": values_quant  # shape: 2,32,3,2,32
    }, path)


#extract_sparse_tensor(network.backbone.subm0a, "w_sparse_data_subm.pt")
#extract_sparse_tensor(network.backbone.spconv0, "w_sparse_data_spconv.pt")

##BEV

weight = network.backbone.toBEV0.weight.data  # [64, 24, 1, 1, 64]
wgt_alpha = network.backbone.toBEV0.wgt_alpha
#print(weight[0,:,:,:,:])
out_ch, z_dim, y_dim, x_dim, in_ch = weight.shape  # (64, 24, 1, 1, 64)

# Step 1: Index Tensor (always y=0, x=0)
z_coord = torch.arange(z_dim) 
yx_coord = torch.tensor([[0, 0]]).repeat(z_dim, 1)  # [24, 2]
zyx_coord = torch.cat([z_coord.view(-1, 1), yx_coord], dim=1)  # [24, 3]

index_tensor = zyx_coord.unsqueeze(0).repeat(out_ch, 1, 1).view(2, 32, 24, 3)  # [64, 24, 3]

# Step 2: Value Tensor: [64, 24, 64]
# Reorder weight to [64, 24, 64]
value_tensor = weight.view(out_ch, z_dim, in_ch).view(2, 32, 24, 2, 32) # since y=1, x=1
scale_divisor = 2 ** 3 - 1
delta = wgt_alpha / scale_divisor
values_quant = torch.round(value_tensor / delta).clamp(-scale_divisor, scale_divisor).to(torch.int8)
print(values_quant[0,0,0,:,:])

#for j in range(24):
#    for i in range (64): 
#        print(index_tensor[i,j,:])
#        print(value_tensor[i,j,0,:])

# Final result
w_sparse_bev = {
    "indices": index_tensor,      # [2, 32, 24, 3]  (z, y, x) = (z, 0, 0)
    "values": values_quant       # [2, 32, 24, 2, 32] all input channels at each z
}

torch.save(w_sparse_bev, "w_sparse_data_toBEV.pt")


weight = network.backbone.convtrans2d1.weight.data 
wgt_alpha = network.backbone.convtrans2d1.wgt_alpha

weight = weight.permute(1, 0, 2, 3).contiguous()     #[256, 128, 6, 6]
out_ch, in_ch, H, W = weight.shape
print(weight.shape) #torch.Size([128, 256, 6, 6])
indices, values = extract_nonzero_indices_values(weight)
#print(indices.shape) # 196608, 4
#print(values.shape) #196608 -> 256, 6, 128
#print(indices[0:20])
#print(values[0:20])
sort_key = (
    indices[:, 0] * 1000000 +
    indices[:, 1] * 10000 +
    indices[:, 2] * 100 +
    indices[:, 3]
)
sorted_idx = torch.argsort(sort_key)
indices_sorted = indices[sorted_idx]
values_sorted = values[sorted_idx]
yx_coords = indices_sorted[:, 2:4]  # (y, x)
yx_coords = yx_coords - 2
z = torch.zeros_like(yx_coords[:, :1])  # z = 0
zyx = torch.cat([z, yx_coords], dim=1)  # shape: [N, 3]

# Step 5-1: index reshape [8, 32, 4, 6, 3]
index_tensor = zyx.view(out_ch, in_ch, 6, 3).view(8, 32, 4, 32, 6, 3)
index_tensor = index_tensor[:,:,:,0,:,:] 


# Step 5-2: value reshape [8, 32, 6, 4, 32]
value_tensor = values_sorted.view(out_ch, in_ch, 6).permute(0, 2, 1).view(8, 32, 6, 4, 32)  # [out, kernel_idx, in]
scale_divisor = 2 ** 3 - 1
delta = wgt_alpha / scale_divisor
values_quant = torch.round(value_tensor / delta).clamp(-scale_divisor, scale_divisor).to(torch.int8)
print(values_quant[0,0,:,:,:])

w_sparse_transpose = {
    "indices": index_tensor,     
    "values": values_quant
}
#torch.save(w_sparse_transpose, "w_sparse_data_convtrans2d1.pt")
