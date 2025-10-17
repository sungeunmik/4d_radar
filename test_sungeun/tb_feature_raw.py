import torch
import numpy as np
# Load the dictionary from the file
loaded_dict = torch.load('sp_data_raw.pt')

# Access the tensors
pre = loaded_dict['rdr_sparse_pre']
post = loaded_dict['rdr_sparse_post']


print(len(pre))
print(len(pre[0]))
print(pre[500:510])

pre = pre[np.where((pre[:, 1] > -16.) & (pre[:, 1] < 16.))]
# Find indices where the second element is the specific value
print(pre)
mask = np.isclose(pre[:, 1], -15.8, atol=1e-5)
# Filter the tensor
filtered_pre = pre[mask]

# Print the result
print(filtered_pre)
mask = np.isclose(filtered_pre[:, 2], -1.8, atol=1e-5)
# Filter the tensor
filtered_pre = filtered_pre[mask]

# Print the result
print(filtered_pre)

print(len(post))
print(len(post[0]))
print(post[0:10])