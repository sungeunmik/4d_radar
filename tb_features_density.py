import torch
import numpy as np

torch.set_printoptions(threshold=torch.inf)

# Load the dictionary from the file
loaded_dict = torch.load('sp_data_c1.pt')

# Access the tensors
sp_indices = loaded_dict['sp_indices']
sp_features = loaded_dict['sp_features']

for i in range (100):
    print(i,'-th iter')
    print(sp_features[i].shape)
    # Compute min and max values
    min_value = sp_features[i].min().item()
    max_value = sp_features[i].max().item()

    print(f"Min value of sp_features: {min_value}")
    print(f"Max value of sp_features: {max_value}")

total_density = 0  # Accumulate density percentages
num_tensors = len(sp_features)
print(f"Total tensors: {num_tensors}")

for i in range(num_tensors):
    tensor = sp_features[i]


    # Calculate total elements
    total_elements = tensor.numel()

    # Calculate nonzero elements
    nonzero_elements = torch.count_nonzero(tensor).item()

    # Compute density percentage
    density_percentage = (nonzero_elements / total_elements) * 100
    total_density += density_percentage  # Accumulate for averaging

    print(f"Tensor {i}: Shape = {tensor.shape}")
    print(f"Total Elements: {total_elements}, Nonzero Elements: {nonzero_elements}")
    print(f"Density Percentage: {density_percentage:.2f}%\n")

# Compute the average density percentage
average_density = total_density / num_tensors if num_tensors > 0 else 0

print(f"\nAverage Density Percentage Across All Tensors: {average_density:.2f}%")








