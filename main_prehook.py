import os
import torch
from torch.utils.data import DataLoader

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

from pipelines.pipeline_detection_v1_1 import PipelineDetection_v1_1
from models.backbone_3d.quant_layer import QuantSparseConv3d, QuantSubMConv3d, QuantConvTranspose2d 

PATH_CONFIG = './configs/cfg_RTNH_fine_wide.yml'


class SaveOutput:
    def __init__(self):
        self.outputs = []
    def __call__(self, module, module_in):
        self.outputs.append(module_in)
    def clear(self):
        self.outputs = []


def setup_pre_hooks(model, hook_storage):
    for layer in model.modules():
        if isinstance(layer, (QuantSparseConv3d, QuantSubMConv3d, QuantConvTranspose2d)):
            print(f"Hook registered for {layer.__class__.__name__}")
            layer.register_forward_pre_hook(hook_storage)


if __name__ == '__main__':
    torch.cuda.empty_cache()

    # Load pipeline + model
    pline = PipelineDetection_v1_1(path_cfg=PATH_CONFIG, mode='train')
    model = pline.network.to('cuda').eval()

    # Register hooks
    hook_storage = SaveOutput()
    setup_pre_hooks(model, hook_storage)

    # Setup DataLoader
    dataset = pline.dataset_train
    cfg = pline.cfg
    data_loader_train = DataLoader(
        dataset,
        batch_size=cfg.OPTIMIZER.BATCH_SIZE,
        shuffle=False,
        collate_fn=dataset.collate_fn,
        num_workers=cfg.OPTIMIZER.NUM_WORKERS,
        drop_last=True
    )

    # Get one batch
    dataiter = iter(data_loader_train)
    batch = next(dataiter)
    for key in batch:
        if isinstance(batch[key], torch.Tensor):
            batch[key] = batch[key].to('cuda')

    # Run one forward pass
    with torch.no_grad():
        _ = model(batch)

    # Analyze captured inputs
    print(f"Total layers captured: {len(hook_storage.outputs)}")
    for i, input_tuple in enumerate(hook_storage.outputs):
        #print(f"[Layer {i}] Input shape: {input_tuple[0].dense().shape}")
        x = input_tuple[0]  # Only take first input
        print(f"\n[Layer {i}] Type: {type(x)}")        
        if hasattr(x, 'dense'):  # Likely a SparseConvTensor
            print(f"  Sparse Input: dense shape = {x.dense().shape}, features shape = {x.features.shape}")
        elif isinstance(x, torch.Tensor):
            print(f"  Dense Input: tensor shape = {x.shape}")
        else:
            print("  Unknown input type")
    captured_inputs = {}

    for i, inp in enumerate(hook_storage.outputs):
        x = inp[0]
        if hasattr(x, 'features') and hasattr(x, 'indices'):  # SparseConvTensor
            captured_inputs[f'layer_{i}'] = {
                'type': 'sparse',
                'features': x.features.detach().cpu(),
                'indices': x.indices.detach().cpu(),
                'shape': x.spatial_shape
            }
        elif isinstance(x, torch.Tensor): #dense tensor
            captured_inputs[f'layer_{i}'] = {
                'type': 'dense',
                'tensor': x.detach().cpu()
            }
        else:
            print(f"[Warning] Unknown input type at layer {i}: {type(x)}")

    save_path = '/root/share/captured_hook_inputs.pt'
    torch.save(captured_inputs, save_path)
    print(f"Captured inputs saved to {save_path}")



