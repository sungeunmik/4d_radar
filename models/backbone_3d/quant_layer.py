import torch.nn as nn
import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import random
import numpy as np
import spconv.pytorch as spconv
from torch.autograd import Function
# Weight Quantization
def weight_sign_quantization(b):     

    b=b-1
    
    def uniform_quant(x, b):
        xdiv = x.mul((2 ** b - 1))
        xhard = xdiv.round().div(2 ** b - 1)   #Resolution will be multiplied later!!
        return xhard

    class _pq(Function):
        @staticmethod
        def forward(ctx, input, alpha):
            #input = (input - input.data.mean()) / input.data.std()  #weight normalization
            input = input.div(alpha)
            input_c = input.clamp(min=-1, max=1)
            sign = input_c.sign()
            input_abs = input_c.abs()
            input_q = uniform_quant(input_abs, b).mul(sign)
            ctx.save_for_backward(input, input_q)
            input_q = input_q.mul(alpha)  #Resolution will be multiplied later!!
            return input_q

        @staticmethod
        def backward(ctx, grad_output):
            grad_input = grad_output.clone()
            input, input_q = ctx.saved_tensors
            i = (input.abs() > 1.).float()
            sign = input.sign()
            grad_alpha = (grad_output * (sign*i + (0.0)*(1 - i))).sum()
            grad_input = grad_input * (1 - i)
            return grad_input, grad_alpha

    return _pq.apply


def input_unsign_quantization(b):

    def uniform_quant(x, b=4):
        xdiv = x.mul(2 ** b - 1)
        xhard = xdiv.round().div(2 ** b - 1)   #Resolution will be multiplied later!!
        return xhard

    class _uq(torch.autograd.Function):
        @staticmethod
        def forward(ctx, input, alpha):
            input=input.div(alpha)
            input_c = input.clamp(max=1)
            input_q = uniform_quant(input_c, b)
            ctx.save_for_backward(input, input_q)
            input_q = input_q.mul(alpha)      # during inference we only aim to use integer
            return input_q

        @staticmethod
        def backward(ctx, grad_output):
            grad_input = grad_output.clone()
            input, input_q = ctx.saved_tensors
            i = (input > 1.).float()
            #grad_alpha = (grad_output * (i + (input_q - input) * (1 - i))).sum()
            grad_alpha = (grad_output * (i + (0.0)*(1-i))).sum()
            grad_input = grad_input*(1-i)
            return grad_input, grad_alpha

    return _uq().apply


class QuantSparseConv3d(spconv.SparseConv3d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False, indice_key=None):
        super(QuantSparseConv3d, self).__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, groups,
                                          bias, indice_key)
        #print(self.weight.shape)
        #print(self.weight.shape[1:4])
        self.net = spconv.SparseConv3d( in_channels=self.weight.shape[4],out_channels=self.weight.shape[0], kernel_size=(self.weight.shape[1:4]), stride=self.stride,
            padding=self.padding, dilation=self.dilation, groups=self.groups, bias=self.bias)
        print(kernel_size)
        self.layer_type = 'QuantSparseConv3d'
        self.bit = 4
        self.weight_quant = weight_sign_quantization(self.bit)
        self.act_alq = input_unsign_quantization(self.bit)
        self.act_alpha = torch.nn.Parameter(torch.tensor(7.0))
        self.wgt_alpha = torch.nn.Parameter(torch.tensor(0.5))
        self.weight_q  = torch.nn.Parameter(torch.zeros([out_channels, *kernel_size, in_channels]))
        
    def forward(self, x):
        weight_q = self.weight_quant(self.weight, self.wgt_alpha)   
        #print(weight_q.shape)    
        self.weight_q = torch.nn.Parameter(weight_q)  # Store weight_q during the training
        self.net.weight.data.copy_(weight_q)

        #self.act_alpha = self.sigma_3(x.features)

        quant_activation = self.act_alq(x.features, self.act_alpha)
        x = x.replace_feature(quant_activation)
        return self.net(x) 

    def sigma_3(self, value):
        mean = value.mean()
        std = value.std()
        return torch.max(mean + 3*std, torch.tensor(1e-6, device=value.device))

    def show_params(self):
        wgt_alpha = round(self.weight_quant.wgt_alpha.data.item(), 3)
        act_alpha = round(self.act_alpha.data.item(), 3)
        print('clipping threshold weight alpha: {:2f}, activation alpha: {:2f}'.format(wgt_alpha, act_alpha))


class QuantSubMConv3d(spconv.SubMConv3d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False, indice_key=None):
        super(QuantSubMConv3d, self).__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, groups,
                                          bias, indice_key)

        self.net = spconv.SubMConv3d( in_channels=self.weight.shape[4],out_channels=self.weight.shape[0], kernel_size=self.weight.shape[2], stride=self.stride,
            padding=self.padding, dilation=self.dilation, groups=self.groups, bias=self.bias)
        
        self.layer_type = 'QuantSubMConv3d'
        self.bit = 4
        self.weight_quant = weight_sign_quantization(self.bit)
        self.act_alq = input_unsign_quantization(self.bit)
        self.act_alpha = torch.nn.Parameter(torch.tensor(7.0))
        self.wgt_alpha = torch.nn.Parameter(torch.tensor(0.5))
        self.weight_q  = torch.nn.Parameter(torch.zeros([out_channels, kernel_size, kernel_size, kernel_size, in_channels]))
        
    def forward(self, x):
        weight_q = self.weight_quant(self.weight, self.wgt_alpha)       
        self.weight_q = torch.nn.Parameter(weight_q)  # Store weight_q during the training
        self.net.weight.data.copy_(weight_q)

        #self.act_alpha = self.sigma_3(x.features)

        quant_activation = self.act_alq(x.features, self.act_alpha)
        x = x.replace_feature(quant_activation)
        return self.net(x)

    def sigma_3(self, value):
        mean = value.mean()
        std = value.std()
        return torch.max(mean + 3*std, torch.tensor(1e-6, device=value.device))

    def show_params(self):
        wgt_alpha = round(self.weight_quant.wgt_alpha.data.item(), 3)
        act_alpha = round(self.act_alpha.data.item(), 3)
        print('clipping threshold weight alpha: {:2f}, activation alpha: {:2f}'.format(wgt_alpha, act_alpha))


class QuantConvTranspose2d(nn.ConvTranspose2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, dilation=1, groups=1, bias=True):
        super(QuantConvTranspose2d, self).__init__(in_channels, out_channels, kernel_size, stride, padding, output_padding, dilation, groups, bias)

        # Define quantization functions
        self.bit = 4
        self.weight_quant = weight_sign_quantization(self.bit)  # Weight quantization function
        self.act_alq = input_unsign_quantization(self.bit)      # Activation quantization function

        # Learnable scaling parameters for weight and activation quantization
        self.act_alpha = nn.Parameter(torch.tensor(7.0))
        self.wgt_alpha = nn.Parameter(torch.tensor(0.5))

        # Quantized weight storage
        self.weight_q = nn.Parameter(torch.zeros_like(self.weight))

    def forward(self, x):
        # Apply weight quantization
        weight_q = self.weight_quant(self.weight, self.wgt_alpha)
        self.weight_q = nn.Parameter(weight_q)  # Store quantized weights

        #self.act_alpha = self.sigma_3(x)

        # Apply activation quantization
        quant_activation = self.act_alq(x, self.act_alpha)

        # Perform convolution using quantized weights
        return nn.functional.conv_transpose2d(quant_activation, weight_q, bias=self.bias, stride=self.stride,
                                              padding=self.padding, output_padding=self.output_padding)

    def sigma_3(self, value):
        mean = value.mean()
        std = value.std()
        return torch.max(mean + 3*std, torch.tensor(1e-6, device=value.device))

    def show_params(self):
        """Print quantization parameters for debugging."""
        wgt_alpha = round(self.wgt_alpha.data.item(), 3)
        act_alpha = round(self.act_alpha.data.item(), 3)
        print(f"Clipping threshold weight alpha: {wgt_alpha}, activation alpha: {act_alpha}")


