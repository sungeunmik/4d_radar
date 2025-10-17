import torch

# Load the dictionary from the file
loaded_dict = torch.load('sp_data_preprocess.pt')

sp_pre_roi = loaded_dict['sp_pre_roi']
sp_post_roi = loaded_dict['sp_post_roi']
# Access the tensors
torch.set_printoptions(threshold=torch.inf)

print('pre roi')
print(len(sp_pre_roi))
print(len(sp_pre_roi[10]))
print(len(sp_pre_roi[10][0])) #x, y, z

sp_pre_roi_tensor = sp_pre_roi[10].clone().detach()
print(sp_pre_roi_tensor)

print('post roi')

print(len(sp_post_roi))
print(len(sp_post_roi[10]))
print(len(sp_post_roi[10][0])) 

sp_post_roi_tensor = sp_post_roi[10].clone().detach()
print(sp_post_roi_tensor)


roi_mask = (
    (sp_pre_roi_tensor[:, 0] > 0) & (sp_pre_roi_tensor[:, 0] < 72) &
    (sp_pre_roi_tensor[:, 1] > -16) & (sp_pre_roi_tensor[:, 1] < 16) &
    (sp_pre_roi_tensor[:, 2] > -2) & (sp_pre_roi_tensor[:, 2] < 7.6))

sp_pre_roi_tensor = sp_pre_roi_tensor[roi_mask]
print('post roi - test')


print(sp_pre_roi_tensor.shape)
print(sp_pre_roi_tensor)



# Print the average values
#print('average values for each entry:', average_values)
#print(average_values.mean()) #5.08
#print(average_values.median()) #5.07
#print(average_values.max())
#print(average_values.min())
