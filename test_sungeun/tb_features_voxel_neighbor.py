
import torch

# Load the dictionary from the file
loaded_dict = torch.load('/root/k_radar/K-Radar/sp_data_c1.pt')

# Access the tensors
sp_features = loaded_dict['sp_features']
sp_indices = loaded_dict['sp_indices']

print(len(sp_features))  # 37
print(sp_features[9].shape)
print(len(sp_features[0][0]))  # 234080 32
print(sp_indices[9].shape)  # 234080 4
print(sp_indices[9])
avg_list = []
for i in range (36):

    # Use pre-loaded sparse indices
    sp_indices_org = torch.tensor(sp_indices[i]).clone().detach().to(torch.long)  # Ensure it's long

    # Voxel grid shape and batch size
    batch_size = 8
    spatial_shape = (24, 80, 180)  # Shape of the voxel grid (x, y, z)

    # Create a sparse binary tensor for the active voxels
    sparse_tensor = torch.zeros((batch_size, *spatial_shape), dtype=torch.float32)
    sparse_tensor[sp_indices_org[:, 0], sp_indices_org[:, 1], sp_indices_org[:, 2], sp_indices_org[:, 3]] = 1

    # Define a 3x3x3 kernel for neighbor counting
    kernel = torch.ones((1, 1, 3, 3, 3), dtype=torch.float32)  # Kernel shape: (out_channels, in_channels, d, h, w)

    # Add a channel dimension to sparse_tensor for convolution
    sparse_tensor = sparse_tensor.unsqueeze(1)  # Shape: (batch_size, 1, 24, 80, 180)

    # Perform 3D convolution for neighbor counting
    neighbor_counts = torch.nn.functional.conv3d(
        sparse_tensor, kernel, padding=1  # Padding ensures the same spatial dimensions
    ).squeeze(1)  # Shape: (batch_size, 24, 80, 180)

    # Function to get neighbor counts for a specific batch
    def get_neighbor_counts_for_batch(batch_id, sp_indices, neighbor_counts):
        # Filter indices for the specific batch
        batch_indices = sp_indices[sp_indices[:, 0] == batch_id][:, 1:]
        # Get neighbor counts for the active voxels in the batch
        neighbor_counts_for_active = neighbor_counts[batch_id][
            batch_indices[:, 0], batch_indices[:, 1], batch_indices[:, 2]
        ]
        return neighbor_counts_for_active

    # Process neighbor counts for each batch
    batch_neighbor_counts = {}
    for batch_id in range(batch_size):
        batch_neighbor_counts[batch_id] = get_neighbor_counts_for_batch(
            batch_id, sp_indices_org, neighbor_counts
        )

    # Print neighbor counts for each batch
    for batch_id, counts in batch_neighbor_counts.items():
        print(f"Batch {batch_id}: {counts}")
        print(counts.shape)

    # Extract the neighborhood counts for all active voxels
    neighbor_counts_for_active = neighbor_counts[
        sp_indices_org[:, 0], sp_indices_org[:, 1], sp_indices_org[:, 2], sp_indices_org[:, 3]
    ]

    print(neighbor_counts_for_active)
    print(neighbor_counts_for_active.shape)



    # Compute the average number of neighbors for all active voxels
    average_neighbors = neighbor_counts_for_active.float().mean()

    # Print the result
    print(f"{i} Average number of neighbors: {average_neighbors.item():.2f}")
    avg_list.append(average_neighbors.item())  # Append scalar value to the list

# Convert avg_list to a tensor to calculate the overall mean
average_neighbors_all = torch.tensor(avg_list).mean().item()
print(f"Overall average neighbors: {average_neighbors_all:.2f}")
