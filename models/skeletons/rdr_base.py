import torch
import torch.nn as nn

from models import pre_processor, backbone_2d, backbone_3d, head, roi_head


class PruneWeightTensor_Grouped_in_out(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, k, groups=32, decay=0.0002):
        """
        Retains the top-k elements within each of the 3 groups of 9 kernels 
        in a 3x3x3 weight tensor and ensures the pruning pattern is identical within 
        each of the 32 input-output channel groups.

        Args:
            weight (torch.Tensor): Input weight tensor of shape (out_channel, 3, 3, 3, in_channel).
            k (int): Number of elements to retain per 9-element group.
            groups (int): Number of input-output channel groups to share the same pruning pattern.
            decay (float): Decay factor for sparsity regularization in backward pass.

        Returns:
            pruned_weight (torch.Tensor): Weight tensor with only the top-k elements retained per group.
        """
         # Save input weight for backward pass
        ctx.save_for_backward(weight)

        # Extract dimensions
        out_channels, _, _, _, in_channels = weight.shape  # (out_channel, 3, 3, 3, in_channel)

        # Ensure both out_channels and in_channels are divisible by groups
        assert out_channels % groups == 0, "Number of output channels must be divisible by the group size."
        assert in_channels % groups == 0, "Number of input channels must be divisible by the group size."

        group_size_out = out_channels // groups  # Compute the size of each output group
        group_size_in = in_channels // groups  # Compute the size of each input group

        # Reshape weight to group input and output channels together
        weight_grouped = weight.view(group_size_out, groups, 3, 9, group_size_in, groups)  # Shape: (groups, group_size_out, 3, 3, 3, groups, group_size_in)

        # Compute absolute values for selecting top-k within each 9-element group
        abs_values = weight_grouped.abs().sum(dim=1).sum(dim=-1)  # Sum across input and output groups to maintain consistent pruning

        # Get top-k indices within each group
        _, retain_indices = torch.topk(abs_values, k=k, dim=2, largest=True)

        # Create a zero mask for pruning
        mask = torch.zeros_like(abs_values)

        # Scatter ones to retain the top-k elements within each group
        mask.scatter_(dim=2, index=retain_indices, value=1)  # Apply top-k selection per 9-group

        # Expand mask across input and output channel groups
        mask = mask.unsqueeze(1).unsqueeze(-1).expand(group_size_out, groups, -1, -1, group_size_in, groups)  
        # Shape: (groups, group_size_out, 3, 9, groups, group_size_in)

        # Reshape mask back to match weight tensor shape
        mask = mask.reshape(out_channels, 3, 3, 3, in_channels)  # Merge groups back into input-output channels
        
        # Apply the mask to prune the weight tensor
        pruned_weight = weight * mask
        '''
        for i in range (2):
            for j in range (2):
                print(i, j)
                print(pruned_weight[i*32,:,:,:,j*32])
                print(pruned_weight[i*32+1,:,:,:,j*32])
                print(pruned_weight[i*32,:,:,:,j*32+1])
                print(pruned_weight[i*32+1,:,:,:,j*32+1])
        '''
        return pruned_weight

    @staticmethod
    def backward(ctx, grad_output):
        # Retrieve the weight from the forward pass
        weight, = ctx.saved_tensors

        # Apply gradient with sparsity decay only to pruned positions
        grad_weight = grad_output + 0.0002 * weight

        return grad_weight, None, None, None  # No gradients for `k` or `groups`

class PruneWeightTensor_Grouped_in_v2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, prune=3, groups=32, decay=0.0002):
        """
        Retains the top-k elements within each of the 3 groups of 9 kernels 
        in a 3x3x3 weight tensor and ensures the pruning pattern is identical within 
        each of the 32 input-output channel groups.

        Args:
            weight (torch.Tensor): Input weight tensor of shape (out_channel, 3, 3, 3, in_channel).
            k (int): Number of elements to retain per 9-element group.
            groups (int): Number of input-output channel groups to share the same pruning pattern.
            decay (float): Decay factor for sparsity regularization in backward pass.

        Returns:
            pruned_weight (torch.Tensor): Weight tensor with only the top-k elements retained per group.
        """
         # Save input weight for backward pass
        ctx.save_for_backward(weight)

        # Extract dimensions
        out_channels, _, _, _, in_channels = weight.shape  # (out_channel, 3, 3, 3, in_channel)

        # Ensure both out_channels and in_channels are divisible by groups
        assert in_channels % groups == 0, "Number of input channels must be divisible by the group size."

        group_size_in = in_channels // groups  # Compute the size of each input group

        # Reshape weight to group input and output channels together
        weight_grouped = weight.view(out_channels, 27, group_size_in, groups)  # Shape: (out, 3, 3, 3, groups, group_size_in)

        # Compute absolute values for selecting top-k within each 9-element group
        abs_values = weight_grouped.abs().sum(dim=-1)  # Sum across input and output groups to maintain consistent pruning

        # Get top-k indices within each group
        _, retain_indices = torch.topk(abs_values, k=prune, dim=1, largest=True)

        # Create a zero mask for pruning
        mask = torch.zeros_like(abs_values)

        # Scatter ones to retain the top-k elements within each group
        mask.scatter_(dim=1, index=retain_indices, value=1)  # Apply top-k selection per 9-group

        # Expand mask across input and output channel groups
        mask = mask.unsqueeze(-1).expand(-1, -1, group_size_in, groups)  

        # Reshape mask back to match weight tensor shape
        mask = mask.reshape(out_channels, 3, 3, 3, in_channels)  # Merge groups back into input-output channels
        
        # Apply the mask to prune the weight tensor
        pruned_weight = weight * mask
        return pruned_weight

    @staticmethod
    def backward(ctx, grad_output):
        # Retrieve the weight from the forward pass
        weight, = ctx.saved_tensors

        # Apply gradient with sparsity decay only to pruned positions
        grad_weight = grad_output + 0.0002 * weight

        return grad_weight, None, None, None  # No gradients for `k` or `groups`


class PruneWeightTensor_Grouped_in(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, k, groups=32, decay=0.0002):
        """
        Retains the top-k elements within each of the 3 groups of 9 kernels 
        in a 3x3x3 weight tensor and ensures the pruning pattern is identical within 
        each of the 32 input-output channel groups.

        Args:
            weight (torch.Tensor): Input weight tensor of shape (out_channel, 3, 3, 3, in_channel).
            k (int): Number of elements to retain per 9-element group.
            groups (int): Number of input-output channel groups to share the same pruning pattern.
            decay (float): Decay factor for sparsity regularization in backward pass.

        Returns:
            pruned_weight (torch.Tensor): Weight tensor with only the top-k elements retained per group.
        """
         # Save input weight for backward pass
        ctx.save_for_backward(weight)
        print(weight[0,:,:,:,0])
        print(weight[1,:,:,:,0])
        print(weight[0,:,:,:,1])

        # Extract dimensions
        out_channels, _, _, _, in_channels = weight.shape  # (out_channel, 3, 3, 3, in_channel)

        # Ensure both out_channels and in_channels are divisible by groups
        assert in_channels % groups == 0, "Number of input channels must be divisible by the group size."

        group_size_in = in_channels // groups  # Compute the size of each input group

        # Reshape weight to group input and output channels together

        #weight = weight.permute(0, 2, 1, 3, 4).contiguous() # z, y, x to y, z, x

        weight_grouped = weight.view(out_channels, 3, 9, group_size_in, groups)  # Shape: (groups, group_size_out, 3, 3, 3, groups, group_size_in)

        # Compute absolute values for selecting top-k within each 9-element group
        abs_values = weight_grouped.abs().sum(dim=-1)  # Sum across input and output groups to maintain consistent pruning

        # Get top-k indices within each group
        _, retain_indices = torch.topk(abs_values, k=1, dim=2, largest=True)

        # Create a zero mask for pruning
        mask = torch.zeros_like(abs_values)

        # Scatter ones to retain the top-k elements within each group
        mask.scatter_(dim=2, index=retain_indices, value=1)  # Apply top-k selection per 9-group

        # Expand mask across input and output channel groups
        mask = mask.unsqueeze(-1).expand(-1, -1, -1, group_size_in, groups)  

        # Reshape mask back to match weight tensor shape
        mask = mask.reshape(out_channels, 3, 3, 3, in_channels)#.permute(0, 2, 1, 3, 4).contiguous()  # Merge groups back into input-output channels
        #print(mask[0,:,:,:,0])
        #print(mask[1,:,:,:,0])
        #print(mask[0,:,:,:,1])

        # Apply the mask to prune the weight tensor
        pruned_weight = weight * mask
        print(pruned_weight[0,:,:,:,0])
        print(pruned_weight[1,:,:,:,0])
        print(pruned_weight[0,:,:,:,1])

        
        return pruned_weight

    @staticmethod
    def backward(ctx, grad_output):
        # Retrieve the weight from the forward pass
        weight, = ctx.saved_tensors

        # Apply gradient with sparsity decay only to pruned positions
        grad_weight = grad_output + 0.0002 * weight

        return grad_weight, None, None, None  # No gradients for `k` or `groups`

class PruneWeightTensor_BEV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, k, height, groups=32, decay=0.0002):
        """
        Retains the top-k elements within each of the 3 groups of 9 kernels 
        in a 3x3x3 weight tensor and ensures the pruning pattern is identical within 
        each of the 32 input-output channel groups.

        Args:
            weight (torch.Tensor): Input weight tensor of shape (out_channel, 3, 3, 3, in_channel).
            k (int): Number of elements to retain per 9-element group.
            groups (int): Number of input-output channel groups to share the same pruning pattern.
            decay (float): Decay factor for sparsity regularization in backward pass.

        Returns:
            pruned_weight (torch.Tensor): Weight tensor with only the top-k elements retained per group.
        """
         # Save input weight for backward pass
        ctx.save_for_backward(weight)

        # Extract dimensions
        out_channels, _, _, _, in_channels = weight.shape  # (out_channel, 3, 3, 3, in_channel)

        # Ensure both out_channels and in_channels are divisible by groups
        assert in_channels % groups == 0, "Number of input channels must be divisible by the group size."

        group_size_in = in_channels // groups  # Compute the size of each input group

        # Reshape weight to group input and output channels together
        weight_grouped = weight.view(out_channels, height, 1, 1, group_size_in, groups)  # Shape: (groups, group_size_out, 3, 3, 3, groups, group_size_in)

        # Compute absolute values for selecting top-k within each 9-element group
        abs_values = weight_grouped.abs().sum(dim=-1)  # Sum across input and output groups to maintain consistent pruning

        # Get top-k indices within each group
        _, retain_indices = torch.topk(abs_values, k=k, dim=1, largest=True)

        # Create a zero mask for pruning
        mask = torch.zeros_like(abs_values)

        # Scatter ones to retain the top-k elements within each group
        mask.scatter_(dim=1, index=retain_indices, value=1)  # Apply top-k selection per 9-group

        # Expand mask across input and output channel groups
        mask = mask.unsqueeze(-1).expand(-1, -1, -1, -1, group_size_in, groups)  

        # Reshape mask back to match weight tensor shape
        mask = mask.reshape(out_channels, height, 1, 1, in_channels)  # Merge groups back into input-output channels
        
        # Apply the mask to prune the weight tensor
        pruned_weight = weight * mask
        return pruned_weight

    @staticmethod
    def backward(ctx, grad_output):
        # Retrieve the weight from the forward pass
        weight, = ctx.saved_tensors

        # Apply gradient with sparsity decay only to pruned positions
        grad_weight = grad_output + 0.0002 * weight

        return grad_weight, None, None, None  # No gradients for `k` or `groups`

class PruneWeightTensor_NM_v2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, k=1, groups=16,decay=0.0002):

         # Save input weight for backward pass
        ctx.save_for_backward(weight)

        # Extract dimensions
        in_channels, out_channels, kernel, kernel = weight.shape  # (out_channel, 3, 3, 3, in_channel)
        #print(weight.shape)
        #print(in_channels)
        # Ensure both out_channels and in_channels are divisible by groups
        assert in_channels % groups == 0, "Number of input channels must be divisible by the group size."

        group_size_in = in_channels // groups  # Compute the size of each input group

        # Reshape weight to group input and output channels together
        weight_grouped = weight.view(group_size_in, groups, out_channels, kernel,  kernel)  
        #print(weight_grouped.shape)
        abs_values = weight_grouped.abs().sum(dim=1)  # Sum across input and output groups to maintain consistent pruning
        #print(abs_values.shape)

        # Get top-k indices within each group
        _, retain_indices = torch.topk(abs_values, k=1, dim=3, largest=True)

        # Create a zero mask for pruning
        mask = torch.zeros_like(abs_values)

        # Scatter ones to retain the top-k elements within each group
        mask.scatter_(dim=3, index=retain_indices, value=1)  # Apply top-k selection per 9-group

        # Expand mask across input and output channel groups
        mask = mask.unsqueeze(1).expand(group_size_in, groups, -1, -1, -1)  

        # Reshape mask back to match weight tensor shape
        mask = mask.reshape(in_channels, out_channels, kernel, kernel)  # Merge groups back into input-output channels
        
        # Apply the mask to prune the weight tensor
        pruned_weight = weight * mask
        return pruned_weight


    @staticmethod
    def backward(ctx, grad_output):
        # Retrieve the weight from the forward pass
        weight, = ctx.saved_tensors

        # Apply gradient with sparsity decay
        grad_weight = grad_output + decay * weight

        return grad_weight, None, None, None  # No gradients for `m`, `n`, or `decay`




class PruneWeightTensor_NM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, k=1, groups=32,decay=0.0002):

         # Save input weight for backward pass
        ctx.save_for_backward(weight)

        # Extract dimensions
        in_channels, out_channels, kernel, kernel = weight.shape  # (out_channel, 3, 3, 3, in_channel)
        #print(weight.shape)
        #print(in_channels)
        # Ensure both out_channels and in_channels are divisible by groups
        assert in_channels % groups == 0, "Number of input channels must be divisible by the group size."

        group_size_in = in_channels // groups  # Compute the size of each input group

        # Reshape weight to group input and output channels together
        weight_grouped = weight.view(group_size_in, groups, out_channels, kernel * kernel)  
        #print(weight_grouped.shape)
        # Compute absolute values for selecting top-k within each 9-element group
        abs_values = weight_grouped.abs().sum(dim=1)  # Sum across input and output groups to maintain consistent pruning
        #print(abs_values.shape)

        # Get top-k indices within each group
        _, retain_indices = torch.topk(abs_values, k=k, dim=2, largest=True)

        # Create a zero mask for pruning
        mask = torch.zeros_like(abs_values)

        # Scatter ones to retain the top-k elements within each group
        mask.scatter_(dim=2, index=retain_indices, value=1)  # Apply top-k selection per 9-group

        # Expand mask across input and output channel groups
        mask = mask.unsqueeze(1).expand(group_size_in, groups, -1, -1)  

        # Reshape mask back to match weight tensor shape
        mask = mask.reshape(in_channels, out_channels, kernel, kernel)  # Merge groups back into input-output channels
        
        # Apply the mask to prune the weight tensor
        pruned_weight = weight * mask
        return pruned_weight


    @staticmethod
    def backward(ctx, grad_output):
        # Retrieve the weight from the forward pass
        weight, = ctx.saved_tensors

        # Apply gradient with sparsity decay
        grad_weight = grad_output + decay * weight

        return grad_weight, None, None, None  # No gradients for `m`, `n`, or `decay`

class PruneWeightTensor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, num_prune, decay=0.0002):
        """
        Prunes 16 elements in each 3x3x3 kernel from a weight tensor

        Args:
            weight (torch.Tensor): Input weight tensor of shape (out_channel, 3, 3, 3, in_channel).
            num_prune (int): Number of elements to prune per kernel (default: 16).

        Returns:
            pruned_weight (torch.Tensor): Pruned weight tensor.
        """
        ctx.save_for_backward(weight)
        
        out_channels, _, _, _, in_channels = weight.shape

        # Flatten the tensor so each 3x3x3 kernel is treated independently
        reshaped = weight.permute(0, 4, 1, 2, 3).reshape(-1, 27)  # Shape: (out_channel * in_channel, 27)

        # Identify the index of the center element
        #center_index = 13  # Center of 3x3x3 kernel

        # Compute absolute values for pruning
        abs_values = reshaped.abs()

        # Ensure the center element is preserved by setting its value to infinity temporarily
        #abs_values[:, center_index] = float('inf')

        # Find indices of the k smallest elements in each kernel
        _, prune_indices = torch.topk(abs_values, k=num_prune, dim=1, largest=False)  # Shape: (out_channel * in_channel, num_prune)

        # Create a mask of ones and scatter zeros to prune indices
        mask = torch.ones_like(reshaped)
        mask.scatter_(dim=1, index=prune_indices, value=0)  # Set pruned elements to 0
        
        # Reshape the mask back to the original weight shape
        mask = mask.view(out_channels, in_channels, 3, 3, 3).permute(0, 2, 3, 4, 1)  # Shape: (out_channel, 3, 3, 3, in_channel)
        #print(mask[0, :, :, :, 0]) 
        #ctx.save_for_backward(mask)

        # Apply the mask to prune the weight tensor
        pruned_weight = weight * mask

        coordinate_sums = mask.sum(dim=(0, 4))  # Shape: (3, 3, 3)
        print(f"Mask sum for each coordinate in the 3x3x3 kernel:\n{coordinate_sums}")

        return pruned_weight

    @staticmethod
    def backward(ctx, grad_output):
        '''
        # Retrieve the mask from the forward pass
        (mask,) = ctx.saved_tensors

        # Gradients flow only through the active weights (masked with 1)
        grad_weight = grad_output * mask

        return grad_weight, None  # No gradients for `num_prune`
        '''
        
        weight, = ctx.saved_tensors
        masks = ctx.masks
        decay = ctx.decay

        # Apply gradient with sparsity decay only to pruned positions
        grad_weight = grad_output + decay * (1 - masks) * weight

        return grad_weight, None  # No gradients for `num_prune`

class PruneWeightTensor_v2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, k, decay=0.0002):
        """
        Retains the top-k elements in each 3x3x3 kernel from a weight tensor.

        Args:
            weight (torch.Tensor): Input weight tensor of shape (out_channel, 3, 3, 3, in_channel).
            k (int): Number of elements to retain per kernel.
            decay (float): Decay factor for sparsity regularization in backward pass.

        Returns:
            pruned_weight (torch.Tensor): Weight tensor with only the top-k elements retained.
        """
        # Save input weight for backward pass
        ctx.save_for_backward(weight)

        # Extract dimensions
        out_channels, _, _, _, in_channels = weight.shape # z, y, x

        # Reshape the tensor to operate on each 3x3x3 kernel independently
        reshaped = weight.permute(0, 4, 2, 1, 3).reshape(-1, 3, 9)  # Shape: (out_channel * in_channel, 3, 9) # y, z, x

        # Compute absolute values for selecting top-k
        abs_values = reshaped.abs()

        # Find indices of the k largest elements in each kernel
        _, retain_indices = torch.topk(abs_values, k=k, dim=2, largest=True)  # Shape: (out_channel * in_channel, 3, k)

        # Create a mask of zeros
        mask = torch.zeros_like(reshaped)

        # Scatter ones to the indices of the top-k elements
        mask.scatter_(dim=2, index=retain_indices, value=1)  # Set retained elements to 1

        # Reshape the mask back to the original weight shape
        mask = mask.view(out_channels, in_channels, 3, 3, 3).permute(0, 3, 2, 4, 1)  # Shape: (out_channel, 3, 3, 3, in_channel) 

        # Apply the mask to prune the weight tensor
        pruned_weight = weight * mask

        return pruned_weight

    @staticmethod
    def backward(ctx, grad_output):
        # Retrieve the weight from the forward pass
        weight, = ctx.saved_tensors

        # Apply gradient with sparsity decay only to pruned positions
        grad_weight = grad_output + decay * weight

        return grad_weight, None  # No gradients for `k`

class PruneWeightTensor_v6(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, k, decay=0.0002):
        """
        Retains the top-k elements in each 3x3x3 kernel from a weight tensor.

        Args:
            weight (torch.Tensor): Input weight tensor of shape (out_channel, 3, 3, 3, in_channel).
            k (int): Number of elements to retain per kernel.
            decay (float): Decay factor for sparsity regularization in backward pass.

        Returns:
            pruned_weight (torch.Tensor): Weight tensor with only the top-k elements retained.
        """
        # Save input weight for backward pass
        ctx.save_for_backward(weight)

        # Extract dimensions
        out_channels, _, _, _, in_channels = weight.shape


        weight_abs = weight.abs()  
        mask_sum = weight_abs.sum(dim=0)  # shape: (3, 3, 3, in_channel)

        # Step 2: Flatten and find top-k indices across in_channel
        flat_mask_sum = mask_sum.permute(3, 2, 1, 0).reshape(in_channels, 3, 9)  
        _, retain_indices_k = torch.topk(flat_mask_sum, k=8, dim=2, largest=True)

        # Step 3: Create mask for top-k elements
        mask_k = torch.zeros_like(flat_mask_sum)
        mask_k.scatter_(dim=2, index=retain_indices_k, value=1)  # top-k 
        mask_k = mask_k.view(in_channels, 3, 3, 3).permute(3, 2, 1, 0)  # Shape: (3, 3, 3, in_channel)
        mask_k = mask_k.unsqueeze(0).expand(out_channels, -1, -1, -1, -1)  # Shape: (out_channel, 3, 3, 3, in_channel)

        weight_8 = weight_abs * mask_k

        # Reshape the tensor to operate on each 3x3x3 kernel independently
        reshaped = weight_8.permute(0, 4, 3, 2, 1).reshape(-1, 3, 9)  # Shape: (out_channel * in_channel, 3, 9)

        # Compute absolute values for selecting top-k
        abs_values = reshaped.abs()

        # Find indices of the k largest elements in each kernel
        _, retain_indices = torch.topk(abs_values, k=k, dim=2, largest=True)  # Shape: (out_channel * in_channel, 3, k)

        # Create a mask of zeros
        mask = torch.zeros_like(reshaped)

        # Scatter ones to the indices of the top-k elements
        mask.scatter_(dim=2, index=retain_indices, value=1)  # Set retained elements to 1

        # Reshape the mask back to the original weight shape
        mask = mask.view(out_channels, in_channels, 3, 3, 3).permute(0, 4, 3, 2, 1)  # Shape: (out_channel, 3, 3, 3, in_channel)

        # Apply the mask to prune the weight tensor
        pruned_weight = weight * mask

        return pruned_weight

    @staticmethod
    def backward(ctx, grad_output):
        # Retrieve the weight from the forward pass
        weight, = ctx.saved_tensors

        # Apply gradient with sparsity decay only to pruned positions
        grad_weight = grad_output + decay * weight

        return grad_weight, None  # No gradients for `k`


class PruneWeightTensor_v3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, k, decay=0.0002):
        """
        Select top-k coordinates based on mask sum and apply the resulting mask.

        Args:
            weight (torch.Tensor): Input weight tensor of shape (out_channel, 3, 3, 3, in_channel).
            k (int): Number of coordinates to retain based on mask sum.

        Returns:
            pruned_weight (torch.Tensor): Weight tensor with the top-k mask applied.
        """
        ctx.save_for_backward(weight)
        #print(weight.shape)
        out_channels, _, _, _, in_channels = weight.shape
        # Step 1: Compute mask sum for each coordinate across out_channel and in_channel using weight
        weight_abs = weight.abs()  # Take absolute values of the weights
        mask_sum = weight_abs.sum(dim=(0))  # Sum across out_channel and in_channel, shape: (3, 3, 3, input channel)
        #print(mask_sum.shape)
        flat_mask_sum = mask_sum.permute(3, 0, 1, 2).reshape(-1, 27)  # Shape: (in_channel, 27)
        #print(flat_mask_sum.shape)

        # Step 2: Flatten the mask sum to find top-k coordinates
        _, retain_indices = torch.topk(flat_mask_sum, k=k, dim=1, largest=True)  # Shape: (in_channel, 27)
        #print(retain_indices.shape)
        # Create a mask of zeros
        mask = torch.zeros_like(flat_mask_sum)

        # Scatter ones to the indices of the top-k elements
        mask.scatter_(dim=1, index=retain_indices, value=1)  # Set retained elements to 1

        mask = mask.unsqueeze(0)
        #print(mask.shape)
        mask = mask.expand(out_channels, -1, -1)
        #print(mask.shape)
        mask = mask.view(out_channels, in_channels, 3, 3, 3).permute(0, 2, 3, 4, 1)  # Shape: (out_channel, 3, 3, 3, in_channel)
        #print(mask.shape)

        #print(mask[0,:,:,:,0])
        #print(mask[1,:,:,:,0])
        #print(mask[0,:,:,:,1])
        # Step 5: Apply the mask to prune the weight tensor
        pruned_weight = weight * mask

        return pruned_weight
 
    @staticmethod
    def backward(ctx, grad_output):
        '''
        # Retrieve the mask from the forward pass
        (mask,) = ctx.saved_tensors

        # Gradients flow only through the active weights (masked with 1)
        grad_weight = grad_output * mask

        return grad_weight, None  # No gradients for `num_prune`
        '''
        
        weight, = ctx.saved_tensors
        masks = ctx.masks
        decay = ctx.decay

        # Apply gradient with sparsity decay only to pruned positions
        grad_weight = grad_output + decay * (1 - masks) * weight

        return grad_weight, None, None  # No gradients for `num_prune`
        


class prune_kernel_N_M(torch.autograd.Function):
    @staticmethod

    def forward(ctx, weight, N, M, decay=0.0002):
        ctx.save_for_backward(weight)
        output = weight.clone()
        out_channels, d, h, w, in_channels = weight.shape
        group = int(out_channels / M)

        masks = []  # To store masks for each `in_channel` slice
        for i in range(in_channels):
            # Extract the weight slice for the current input channel
            weight_slice = weight[:, :, :, :, i]  # Shape: (out_channel, 3, 3, 3)
            
            # Compute the absolute sum of each 3x3x3 kernel
            kernel_sums = weight_slice.abs().view(out_channels, -1).sum(dim=1)  # Shape: (out_channel,)
            # Reshape kernel_sums to (group, M) to apply topk across groups
            kernel_sums_reshaped = kernel_sums.view(group, M)  # Shape: (group, M)

            # Find indices of the smallest N elements in each group
            _, prune_indices = torch.topk(kernel_sums_reshaped, k=N, dim=1, largest=False)  # Shape: (group, N)
            # Create a mask of ones
            mask = torch.ones_like(kernel_sums_reshaped, device=weight.device)  # Shape: (group, M)
            # Scatter zeros at prune_indices to create the mask
            mask.scatter_(dim=1, index=prune_indices, value=0)  # Shape: (group, M)
            #print(mask)
            # Expand the mask to match the kernel shape
            # First, reshape mask back to (out_channels,) to align with the output channels
            mask = mask.view(out_channels)  # Shape: (out_channels,)
            #print(mask)
            # Expand the mask to match the kernel shape (out_channels, 3, 3, 3)
            kernel_mask = mask[:, None, None, None].expand(out_channels, 3, 3, 3)  # Shape: (out_channels, 3, 3, 3)
            #print(kernel_mask)
            # Store the kernel mask for this input channel
            masks.append(kernel_mask)

            # Apply the expanded mask to the weight_slice
            output[:, :, :, :, i] = weight_slice * kernel_mask  # Masking the entire 3x3x3 kernels            

        # Combine all masks into a single tensor for backward use
        ctx.masks = torch.stack(masks, dim=-1)  # Shape: (out_channels, 3, 3, 3, in_channels)
        ctx.decay = decay

        return output

    @staticmethod
    def backward(ctx, grad_output):
        weight, = ctx.saved_tensors
        masks = ctx.masks
        decay = ctx.decay

        # Apply gradient with sparsity decay only to pruned positions
        grad_weight = grad_output + decay * (1 - masks) * weight
        return grad_weight, None, None, None


class PruneWeightTensor_v4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, k, decay=0.0002):
        """
        Prunes k elements in each 3x3 slice of a 3x3x3 kernel from a weight tensor.

        Args:
            weight (torch.Tensor): Input weight tensor of shape (out_channel, 3, 3, 3, in_channel).
            k (int): Number of elements to prune per 3x3 slice.
            decay (float): Decay for sparsity regularization (default: 0.0002).

        Returns:
            pruned_weight (torch.Tensor): Pruned weight tensor.
        """
        ctx.save_for_backward(weight)
        ctx.decay = decay

        out_channels, _, _, _, in_channels = weight.shape

        # Reshape to process each 3x3 slice independently
        reshaped = weight.permute(0, 4, 3, 1, 2).reshape(-1, 3, 9)  # Shape: (out_channel * in_channel, 3, 9)

        # Compute absolute values for pruning
        abs_values = reshaped.abs()

        # Create a mask of ones
        mask = torch.ones_like(reshaped)

        # Prune k elements from each 3x3 slice
        for slice_idx in range(3):  # Loop through the 3 slices
            _, prune_indices = torch.topk(abs_values[:, slice_idx, :], k=k, dim=1, largest=False)
            mask[:, slice_idx, :].scatter_(dim=1, index=prune_indices, value=0)

        # Reshape the mask back to the original weight shape
        mask = mask.view(out_channels, in_channels, 3, 3, 3).permute(0, 3, 4, 2, 1)  # Shape: (out_channel, 3, 3, 3, in_channel)

        # Apply the mask to prune the weight tensor
        pruned_weight = weight * mask

        # Save mask for backward pass
        ctx.masks = mask

        # Log pruning details
        coordinate_sums = mask.sum(dim=(0, 4))  # Shape: (3, 3, 3)
        #print(f"Mask sum for each coordinate in the 3x3x3 kernel:\n{coordinate_sums}")

        return pruned_weight

    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass to apply sparsity decay to pruned positions.

        Args:
            grad_output (torch.Tensor): Gradients flowing from the output.

        Returns:
            grad_weight (torch.Tensor): Gradients for the weight tensor.
            None: No gradients for `k` or `decay`.
        """
        weight, = ctx.saved_tensors
        masks = ctx.masks
        decay = ctx.decay

        # Apply gradient with sparsity decay only to pruned positions
        grad_weight = grad_output + decay * (1 - masks) * weight

        return grad_weight, None, None  # No gradients for `k` or `decay`

class PruneWeightTensor_v5(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, k, m, decay=0.0002):
        """
        Select top-k coordinates based on mask sum and apply the resulting mask.

        Args:
            weight (torch.Tensor): Input weight tensor of shape (out_channel, 3, 3, 3, in_channel).
            k (int): Number of coordinates to retain based on mask sum.

        Returns:
            pruned_weight (torch.Tensor): Weight tensor with the top-k mask applied.
        """
        ctx.save_for_backward(weight)
        out_channels, _, _, _, in_channels = weight.shape

        # Step 1: Compute mask sum across output channels
        weight_abs = weight.abs()  
        mask_sum = weight_abs.sum(dim=0)  # shape: (3, 3, 3, in_channel)

        # Step 2: Flatten and find top-k indices across in_channel
        flat_mask_sum = mask_sum.permute(3, 0, 1, 2).reshape(in_channels, 27)  # Shape: (in_channel, 27)
        _, retain_indices_k = torch.topk(flat_mask_sum, k=k, dim=1, largest=True)

        # Step 3: Create mask for top-k elements
        mask_k = torch.zeros_like(flat_mask_sum)
        mask_k.scatter_(dim=1, index=retain_indices_k, value=1)  # top-k 
        mask_k = mask_k.view(in_channels, 3, 3, 3).permute(1, 2, 3, 0)  # Shape: (3, 3, 3, in_channel)
        mask_k = mask_k.unsqueeze(0).expand(out_channels, -1, -1, -1, -1)  # Shape: (out_channel, 3, 3, 3, in_channel)
        #print(mask_k[0,:,:,:,0])
        #print(mask_k[1,:,:,:,0])
        #print(mask_k[0,:,:,:,1])

        # Apply first pruning mask
        pruned_weight_k = weight_abs * mask_k

        # Step 4: Flatten pruned weights to apply second pruning
        flat_pruned_weight_k = pruned_weight_k.permute(0, 4, 1, 2, 3).reshape(out_channels * in_channels, 27)

        # Step 5: Find top-m indices for each output channel
        _, retain_indices_m = torch.topk(flat_pruned_weight_k, k=m, dim=1, largest=True)
        print(m)
        # Step 6: Create mask for top-m elements
        mask_m = torch.zeros_like(flat_pruned_weight_k)
        mask_m.scatter_(dim=1, index=retain_indices_m, value=1)  # top-m 
        mask_m = mask_m.view(out_channels, in_channels, 3, 3, 3).permute(0, 2, 3, 4, 1)  # Shape: (out_channel, 3, 3, 3, in_channel)
        #print('mask_m',mask_m[0,:,:,:,0])
        #print(mask_m[1,:,:,:,0])
        #print(mask_m[0,:,:,:,1])

        # Apply second pruning mask
        pruned_weight = weight * mask_m

        return pruned_weight

 
    @staticmethod
    def backward(ctx, grad_output):
        '''
        # Retrieve the mask from the forward pass
        (mask,) = ctx.saved_tensors

        # Gradients flow only through the active weights (masked with 1)
        grad_weight = grad_output * mask

        return grad_weight, None  # No gradients for `num_prune`
        '''
        
        weight, = ctx.saved_tensors
        masks = ctx.mask_m
        decay = ctx.decay

        # Apply gradient with sparsity decay only to pruned positions
        grad_weight = grad_output + decay * (1 - masks) * weight

        return grad_weight, None  # No gradients for `num_prune`

class RadarBase(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.cfg_model = cfg.MODEL
        self.list_module_names = [
            'pre_processor', 'backbone', 'head', 'roi_head'
        ]
        self.list_modules = []
        self.build_radar_detector()
    def build_radar_detector(self):
        for name_module in self.list_module_names:
            module = getattr(self, f'build_{name_module}')()
            if module is not None:
                self.add_module(name_module, module) # override nn.Module
                self.list_modules.append(module)

    def build_pre_processor(self):
        if self.cfg_model.get('PRE_PROCESSOR', None) is None:
            return None
        
        module = pre_processor.__all__[self.cfg_model.PRE_PROCESSOR.NAME](self.cfg)
        return module

    def build_backbone(self):
        cfg_backbone = self.cfg_model.get('BACKBONE', None)
        if cfg_backbone is None:
            return None
        
        if cfg_backbone.TYPE == '2D':
            return backbone_2d.__all__[cfg_backbone.NAME](self.cfg)
        elif cfg_backbone.TYPE == '3D':
            return backbone_3d.__all__[cfg_backbone.NAME](self.cfg)
        else:
            return None

    def build_head(self):
        if (self.cfg.MODEL.get('HEAD', None)) is None:
            return None
        module = head.__all__[self.cfg_model.HEAD.NAME](self.cfg)
        return module

    def build_roi_head(self):
        if (self.cfg.MODEL.get('ROI_HEAD', None)) is None:
            return None
        head_module = roi_head.__all__[self.cfg_model.ROI_HEAD.NAME](self.cfg)
        return head_module

    def apply_pruning_mask(self, module):
        # Apply the mask to the weights during the forward pass
        if hasattr(module, 'weight_mask'):
            module.weight.data.mul_(module.weight_mask)
    def get_sparse_weights(self, module, N, M):
        module.weight.data = prune_kernel_N_M.apply(module.weight, N, M)

    def get_sparse_weights_v2(self, module, prune):
        module.weight.data = PruneWeightTensor.apply(module.weight, prune)

    def get_sparse_weights_v3(self, module, prune): #9to1 slice
        #module.weight.data = PruneWeightTensor_v2.apply(module.weight, prune)
        module.weight.data = PruneWeightTensor_Grouped_in.apply(module.weight, prune)
        #module.weight.data = PruneWeightTensor_Grouped_in_v2.apply(module.weight, prune)

    def get_sparse_weights_v4(self, module, k): #fixed coor
        module.weight.data = PruneWeightTensor_v3.apply(module.weight, k)

    def get_sparse_weights_v5(self, module, k, m):
        module.weight.data = PruneWeightTensor_v5.apply(module.weight, k, m)

    def get_sparse_weights_v6(self, module, prune): #9 slice then 8 to 1
        module.weight.data = PruneWeightTensor_v6.apply(module.weight, prune)

    def get_sparse_weights_nm(self, module, k): 
        #module.weight.data = PruneWeightTensor_NM.apply(module.weight, k)
        module.weight.data = PruneWeightTensor_NM_v2.apply(module.weight, k)

    def get_sparse_weights_bev(self, module, prune, height): 
        module.weight.data = PruneWeightTensor_BEV.apply(module.weight, prune, height)

    def forward(self, x):
        '''
        self.apply_pruning_mask(self.backbone.input_conv)

        self.apply_pruning_mask(self.backbone.spconv0)
        self.apply_pruning_mask(self.backbone.subm0a)
        self.apply_pruning_mask(self.backbone.subm0b)

        self.apply_pruning_mask(self.backbone.spconv1)
        self.apply_pruning_mask(self.backbone.subm1a)
        self.apply_pruning_mask(self.backbone.subm1b)
        
        self.apply_pruning_mask(self.backbone.spconv2)
        self.apply_pruning_mask(self.backbone.subm2a)
        self.apply_pruning_mask(self.backbone.subm2b)

        self.get_sparse_weights(self.backbone.spconv2, 7, 8)
        self.get_sparse_weights(self.backbone.subm2a, 7, 8)
        self.get_sparse_weights(self.backbone.subm2b, 7, 8)
        
        self.get_sparse_weights_v2(self.backbone.spconv0, 17)
        self.get_sparse_weights_v2(self.backbone.subm0a, 17)
        self.get_sparse_weights_v2(self.backbone.subm0b, 17)
        
        self.get_sparse_weights_v2(self.backbone.spconv1, 26)
        self.get_sparse_weights_v2(self.backbone.subm1a, 26)
        self.get_sparse_weights_v2(self.backbone.subm1b, 26)
        
        self.get_sparse_weights_v2(self.backbone.spconv2, 26)
        self.get_sparse_weights_v2(self.backbone.subm2a, 26)
        self.get_sparse_weights_v2(self.backbone.subm2b, 26)
        '''
        '''
        self.get_sparse_weights_v4(self.backbone.spconv0, 8)
        self.get_sparse_weights_v4(self.backbone.subm0a, 8)
        self.get_sparse_weights_v4(self.backbone.subm0b, 8)
        
        self.get_sparse_weights_v4(self.backbone.spconv1, 8)
        self.get_sparse_weights_v4(self.backbone.subm1a, 8)
        self.get_sparse_weights_v4(self.backbone.subm1b, 8)
 
        self.get_sparse_weights_v4(self.backbone.spconv2, 8)
        self.get_sparse_weights_v4(self.backbone.subm2a, 8)
        self.get_sparse_weights_v4(self.backbone.subm2b, 8)
        '''
        #1:9
         
        self.get_sparse_weights_v3(self.backbone.spconv0, 3)
        self.get_sparse_weights_v3(self.backbone.subm_low0, 3)
        self.get_sparse_weights_v3(self.backbone.subm0a, 3)
        self.get_sparse_weights_v3(self.backbone.subm0b, 3)
        #self.get_sparse_weights_bev(self.backbone.toBEV0, 12, 24) #8, 24    
        self.get_sparse_weights_nm(self.backbone.convtrans2d0, 3)

        self.get_sparse_weights_v3(self.backbone.spconv1, 3)
        self.get_sparse_weights_v3(self.backbone.subm_low1, 3)        
        self.get_sparse_weights_v3(self.backbone.subm1a, 3)
        self.get_sparse_weights_v3(self.backbone.subm1b, 3)
        #self.get_sparse_weights_bev(self.backbone.toBEV1, 6, 12)   #4, 12 
        self.get_sparse_weights_nm(self.backbone.convtrans2d1, 6)

        self.get_sparse_weights_v3(self.backbone.spconv2, 3)
        self.get_sparse_weights_v3(self.backbone.subm_low2, 3)   
        self.get_sparse_weights_v3(self.backbone.subm2a, 3)
        self.get_sparse_weights_v3(self.backbone.subm2b, 3)
        #self.get_sparse_weights_bev(self.backbone.toBEV2, 3, 6)    #2, 6
        self.get_sparse_weights_nm(self.backbone.convtrans2d2, 12)
        
        #3:16
        ''' 
        self.get_sparse_weights_v5(self.backbone.spconv0, k=16, m=3)
        self.get_sparse_weights_v5(self.backbone.subm0a, k=16, m=3)
        self.get_sparse_weights_v5(self.backbone.subm0b, k=16, m=3)        

        self.get_sparse_weights_v5(self.backbone.spconv1, k=16, m=3)
        self.get_sparse_weights_v5(self.backbone.subm1a, k=16, m=3)
        self.get_sparse_weights_v5(self.backbone.subm1b, k=16, m=3)
   
        self.get_sparse_weights_v5(self.backbone.spconv2, k=16, m=3)
        self.get_sparse_weights_v5(self.backbone.subm2a, k=16, m=3)
        self.get_sparse_weights_v5(self.backbone.subm2b, k=16, m=3)
        '''
        '''
        self.get_sparse_weights_v6(self.backbone.spconv0, 1)
        self.get_sparse_weights_v6(self.backbone.subm0a, 1)
        self.get_sparse_weights_v6(self.backbone.subm0b, 1)
        
        self.get_sparse_weights_v6(self.backbone.spconv1, 1)
        self.get_sparse_weights_v6(self.backbone.subm1a, 1)
        self.get_sparse_weights_v6(self.backbone.subm1b, 1)

        self.get_sparse_weights_v6(self.backbone.spconv2, 1)
        self.get_sparse_weights_v6(self.backbone.subm2a, 1)
        self.get_sparse_weights_v6(self.backbone.subm2b, 1)
        '''
        
        for module in self.list_modules:
            x = module(x)
        return x
