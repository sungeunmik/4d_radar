import torch

# Load the dictionary from the file
loaded_dict = torch.load('sp_data_c2.pt')

# Access the tensors
sp_indices = loaded_dict['sp_indices']

sp_indices = sp_indices[8]
print(sp_indices.shape)
#print(len(sp_indices[8][0])) #234080 32
full_dataset = len(sp_indices)
print(sp_indices[8])
'''
# Block size
block_size = torch.tensor([6, 20, 45])  # Modify as needed

# Define block ranges
block_ranges = [(0, 4), (5, 9), (10, 15), (16, 23)]
j_ranges = [(0, 25), (26, 40), (41, 59), (60, 79)]
k_ranges = [(0, 44), (45, 68), (69, 101), (102, 179)]

# Dictionary to store density values per block
block_densities = {}

# Ensure sp_indices is a list
if not isinstance(sp_indices, list):
    raise TypeError("sp_indices should be a list of tensors.")

# Get total number of sp_indices[n]
num_sp = len(sp_indices)  # Handling list of tensors

# Store total nonzero elements in all blocks
total_nonzero_in_blocks = 0  # This will sum the nonzero elements from all blocks

# Iterate over each sp_indices[n]
for n in range(num_sp):
    sp_indices_n = torch.tensor(sp_indices[n]) if not isinstance(sp_indices[n], torch.Tensor) else sp_indices[n]  # Convert to tensor if needed

    #print(f"\nProcessing sp_indices[{n}], Shape: {sp_indices_n.shape}\n")

    # Loop over blocks
    for idx_i, (start_i, end_i) in enumerate(block_ranges):
        for idx_j, (start_j, end_j) in enumerate(j_ranges):
            for idx_k, (start_k, end_k) in enumerate(k_ranges):

                # Define start and end coordinates
                start_coord = torch.tensor([start_i, start_j, start_k])
                end_coord = torch.tensor([end_i + 1, end_j + 1, end_k + 1])  # +1 for inclusive range

                # Ensure valid indexing
                if sp_indices_n.shape[1] >= 4:
                    mask = (sp_indices_n[:, 1] >= start_coord[0]) & (sp_indices_n[:, 1] < end_coord[0]) & \
                           (sp_indices_n[:, 2] >= start_coord[1]) & (sp_indices_n[:, 2] < end_coord[1]) & \
                           (sp_indices_n[:, 3] >= start_coord[2]) & (sp_indices_n[:, 3] < end_coord[2])

                    # Select indices within the block
                    block_indices = sp_indices_n[mask]

                    # Count nonzero elements in this block
                    num_nonzero = block_indices.shape[0]

                    # Store total nonzero in all blocks for final normalization
                    total_nonzero_in_blocks += num_nonzero  

                    # Store block nonzero count temporarily
                    block_key = (idx_i, idx_j, idx_k)
                    if block_key not in block_densities:
                        block_densities[block_key] = []
                    block_densities[block_key].append(num_nonzero)

# Now normalize each block's density so that the sum across all blocks is 100%
print("\n===== Block-Wise Density Statistics (Normalized) =====\n")
total_density_check = 0
for block_key, num_nonzero_list in block_densities.items():
    # Sum up nonzero elements for this block across sp_indices[n]
    total_nonzero_block = sum(num_nonzero_list)

    # Compute the normalized density
    density = (total_nonzero_block / total_nonzero_in_blocks) * 100 if total_nonzero_in_blocks > 0 else 0

    print(f"Block {block_key}: Density = {density:.2f}%")
    total_density_check += density  # Sum of all densities

print(f"\nTotal Computed Density (Should be Close to 100%): {total_density_check:.2f}%")
'''



'''
# Loop over the blocks based on the custom ranges
for idx_i, (start_i, end_i) in enumerate(block_ranges):
    for idx_j, (start_j, end_j) in enumerate(j_ranges):
        for idx_k, (start_k, end_k) in enumerate(k_ranges):

            # Starting coordinate of the block
            start_coord = torch.tensor([start_i, start_j, start_k])  # 3D start points
        
            # Ending coordinate of the block
            end_coord = torch.tensor([end_i + 1, end_j + 1, end_k + 1])  # +1 to make it inclusive
        
            # Find indices that lie within the current block range
            mask = (sp_indices[:, 1] >= start_coord[0]) & (sp_indices[:, 1] < end_coord[0]) & \
                   (sp_indices[:, 2] >= start_coord[1]) & (sp_indices[:, 2] < end_coord[1]) & \
                   (sp_indices[:, 3] >= start_coord[2]) & (sp_indices[:, 3] < end_coord[2])
        
            # Select the indices that are within the block range
            block_indices = sp_indices[mask]
        
            # Calculate the density for the block
            total_elements = torch.prod(block_size).item()  # Total number of elements in the block
            num_nonzero = block_indices.shape[0]  # Non-zero elements in the block
            
            # Debugging outputs:
            print(f"Block ({idx_i}, {idx_j}, {idx_k}) ({start_i}-{end_i}, {start_j}-{end_j}, {start_k}-{end_k}) indices: {block_indices.shape}")
            
            # Calculate the density
            density = (num_nonzero / (full_dataset)) * 100
            print(f"Portion of block ({idx_i}, {idx_j}, {idx_k}) ({start_i}-{end_i}, {start_j}-{end_j}, {start_k}-{end_k}): {density:.2f}%")
'''

'''
block_size = torch.tensor([12, 40, 60])
print('sub block of 12')
# Loop over the blocks to calculate density
for i in range(2):
    for j in range(2):
        for k in range(3):
            
            # Starting coordinate of the block
            start_coord = torch.tensor([i * block_size[0], j * block_size[1], k * block_size[2]])
        
            # Ending coordinate of the block
            end_coord = start_coord + block_size
        
            # Find indices that lie within the current block range
            mask = (sp_indices[:, 1] >= start_coord[0]) & (sp_indices[:, 1] < end_coord[0]) & \
                   (sp_indices[:, 2] >= start_coord[1]) & (sp_indices[:, 2] < end_coord[1]) & \
                   (sp_indices[:, 3] >= start_coord[2]) & (sp_indices[:, 3] < end_coord[2])
        
            # Select the indices that are within the block range
            block_indices = sp_indices[mask]
        
            # Calculate the density for the block
            total_elements = torch.prod(block_size).item()  # Total number of elements in the block
            num_nonzero = block_indices.shape[0]  # Non-zero elements in the block
            
            # Debugging outputs:
            print(f"Block ({i}, {j}, {k}) indices: {block_indices.shape}")
            #print(f"Block ({i}, {j}, {k}) non-zero count: {num_nonzero}")
            #print(f"Total elements in block ({i}, {j}, {k}): {total_elements}")
            #print(f"Mask sum for block ({i}, {j}, {k}):", mask.sum().item())  # Check how many indices are selected
            
            # Calculate the density
            density = (num_nonzero / (full_dataset)) * 100
            print(f"Portion of block ({i}, {j}, {k}): {density:.2f}%")
'''


block_size = torch.tensor([4, 10, 10])
print('sub block of 16')
# Loop over the blocks to calculate density
for i in range(6):
    for j in range(8):
        for k in range(180):
            
            # Starting coordinate of the block
            start_coord = torch.tensor([i * block_size[0], j * block_size[1], k * block_size[2]])
        
            # Ending coordinate of the block
            end_coord = start_coord + block_size
        
            # Find indices that lie within the current block range
            mask = (sp_indices[:, 1] >= start_coord[0]) & (sp_indices[:, 1] < end_coord[0]) & \
                   (sp_indices[:, 2] >= start_coord[1]) & (sp_indices[:, 2] < end_coord[1]) & \
                   (sp_indices[:, 3] >= start_coord[2]) & (sp_indices[:, 3] < end_coord[2])
        
            # Select the indices that are within the block range
            block_indices = sp_indices[mask]
        
            # Calculate the density for the block
            total_elements = torch.prod(block_size).item()  # Total number of elements in the block
            num_nonzero = block_indices.shape[0]  # Non-zero elements in the block
            
            # Debugging outputs:
            print(f"Block ({i}, {j}, {k}) indices: {block_indices.shape}")
            #print(f"Block ({i}, {j}, {k}) non-zero count: {num_nonzero}")
            #print(f"Total elements in block ({i}, {j}, {k}): {total_elements}")
            #print(f"Mask sum for block ({i}, {j}, {k}):", mask.sum().item())  # Check how many indices are selected
            
            # Calculate the density
            density = (num_nonzero / (full_dataset)) * 100
            print(f"Portion of block ({i}, {j}, {k}): {density:.2f}%")












'''
tensor_shape = torch.tensor([24, 80, 180])
block_size = torch.tensor([6, 20, 45])

# Calculate the density of each block
for i in range(4):
    for j in range(4):
        for k in range (4):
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
            print(f"Density of block ({i}, {j}, {k}):", density)
#print('density', torch.count_nonzero(sp_features[0]) / sp_features[0].numel())

'''

