import torch

# Load the dictionary from the file
loaded_dict = torch.load('sp_data.pt')

# Access the tensors
sp_features = loaded_dict['sp_features']
sp_indices = loaded_dict['sp_indices']

print(len(sp_features)) #37

print(sp_features[9].shape)
print(len(sp_features[0][0])) #234080 32
print(sp_indices[9].shape)

print(sp_indices[9])
sp_indices = torch.tensor(sp_indices[11]).clone().detach() 
# Block size [12, 40, 90]
block_size = torch.tensor([12, 40, 90])

# Loop over the blocks to calculate density
for i in range(2):
    for j in range(2):
        for k in range(2):
            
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
            print(f"Block ({i}, {j}, {k}) non-zero count: {num_nonzero}")
            #print(f"Total elements in block ({i}, {j}, {k}): {total_elements * 8}")
            #print(f"Mask sum for block ({i}, {j}, {k}):", mask.sum().item())  # Check how many indices are selected
            
            # Calculate the density
            density = (num_nonzero / (total_elements * 8)) * 100
            print(f"Density of block ({i}, {j}, {k}): {density:.2f}%")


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


