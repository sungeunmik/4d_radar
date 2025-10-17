import torch

# Load the dictionary from the file
loaded_dict = torch.load('sp_data_voxel.pt')

# Access the tensors
sp_features = loaded_dict['voxel_features']
sp_indices = loaded_dict['voxel_coords']
vox_in = loaded_dict['vox_in']

#print(len(sp_features))
print(len(sp_features[0]))
print(len(sp_features[0][0]))
print(len(sp_features[0][0][0]))

print(sp_features[0])


print(len(sp_indices[0]))
print(len(sp_indices[0][0]))
#print(len(sp_indices[10][0][0]))
print(sp_indices[0])


print(len(vox_in[0]))
print(len(vox_in[0][0]))
print(vox_in[0][0:20])








# Print the average values
#print('average values for each entry:', average_values)
#print(average_values.mean()) #5.08
#print(average_values.median()) #5.07
#print(average_values.max())
#print(average_values.min())
