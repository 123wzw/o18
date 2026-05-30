import torch
import torch.nn as nn
import numpy as np
import os
from typing import Optional, Tuple, Dict
import warnings

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
    TENSORRT_AVAILABLE = True
except ImportError:
    TENSORRT_AVAILABLE = False
    warnings.warn("TensorRT not available, will use PyTorch inference instead")


class TensorRTInferenceEngine:
    def __init__(
        self,
        engine_path: Optional[str] = None,
        fp16: bool = True,
        max_batch_size: int = 1
    ):
        self.engine_path = engine_path
        self.fp16 = fp16
        self.max_batch_size = max_batch_size
        
        self.engine = None
        self.context = None
        self.inputs = []
        self.outputs = []
        self.bindings = []
        self.stream = None
        
        if not TENSORRT_AVAILABLE:
            self.engine = None
            return
        
        self.logger = trt.Logger(trt.Logger.WARNING)
        
        if engine_path and os.path.exists(engine_path):
            self._load_engine(engine_path)
    
    def build_engine(
        self,
        model: nn.Module,
        dummy_input: Tuple[torch.Tensor, torch.Tensor],
        save_path: Optional[str] = None
    ):
        if not TENSORRT_AVAILABLE:
            warnings.warn("TensorRT not available, skipping engine build")
            return
        
        print("Building TensorRT engine...")
        
        onnx_path = save_path.replace('.trt', '.onnx') if save_path else 'temp.onnx'
        
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            input_names=['rays_o', 'rays_d'],
            output_names=['rgb_coarse', 'depth_coarse', 'rgb_fine', 'depth_fine'],
            opset_version=17,
            dynamic_axes={
                'rays_o': {0: 'batch_size'},
                'rays_d': {0: 'batch_size'},
                'rgb_coarse': {0: 'batch_size'},
                'depth_coarse': {0: 'batch_size'},
                'rgb_fine': {0: 'batch_size'},
                'depth_fine': {0: 'batch_size'}
            }
        )
        
        builder = trt.Builder(self.logger)
        config = builder.create_builder_config()
        
        if self.fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        
        config.max_workspace_size = 1 << 30
        
        profile = builder.create_optimization_profile()
        dummy_shape = dummy_input[0].shape
        min_shape = (1, 3)
        opt_shape = (4096, 3)
        max_shape = (8192, 3)
        profile.set_shape('rays_o', min_shape, opt_shape, max_shape)
        profile.set_shape('rays_d', min_shape, opt_shape, max_shape)
        config.add_optimization_profile(profile)
        
        explicit_batch = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(explicit_batch)
        
        parser = trt.OnnxParser(network, self.logger)
        with open(onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                for error in range(parser.num_errors):
                    print(parser.get_error(error))
                raise RuntimeError("Failed to parse ONNX model")
        
        serialized_engine = builder.build_serialized_network(network, config)
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'wb') as f:
                f.write(serialized_engine)
            print(f"TensorRT engine saved to {save_path}")
        
        runtime = trt.Runtime(self.logger)
        self.engine = runtime.deserialize_cuda_engine(serialized_engine)
        self._create_context()
        
        if os.path.exists('temp.onnx'):
            os.remove('temp.onnx')
    
    def _load_engine(self, engine_path: str):
        print(f"Loading TensorRT engine from {engine_path}...")
        
        runtime = trt.Runtime(self.logger)
        with open(engine_path, 'rb') as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        self._create_context()
    
    def _create_context(self):
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        
        for binding in self.engine:
            size = trt.volume(self.engine.get_binding_shape(binding)) * self.max_batch_size
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            self.bindings.append(int(device_mem))
            
            if self.engine.binding_is_input(binding):
                self.inputs.append({'host': host_mem, 'device': device_mem})
            else:
                self.outputs.append({'host': host_mem, 'device': device_mem})
    
    def infer(self, rays_o: np.ndarray, rays_d: np.ndarray) -> Dict[str, np.ndarray]:
        if not TENSORRT_AVAILABLE or self.engine is None:
            raise RuntimeError("TensorRT engine not initialized")
        
        batch_size = rays_o.shape[0]
        
        self.inputs[0]['host'] = np.ascontiguousarray(rays_o)
        self.inputs[1]['host'] = np.ascontiguousarray(rays_d)
        
        for inp in self.inputs:
            cuda.memcpy_htod_async(inp['device'], inp['host'], self.stream)
        
        self.context.execute_async_v2(
            bindings=self.bindings,
            stream_handle=self.stream.handle
        )
        
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out['host'], out['device'], self.stream)
        
        self.stream.synchronize()
        
        outputs = {}
        output_names = ['rgb_coarse', 'depth_coarse', 'rgb_fine', 'depth_fine']
        for i, name in enumerate(output_names):
            output_data = self.outputs[i]['host']
            if name in ['rgb_coarse', 'rgb_fine']:
                outputs[name] = output_data.reshape(batch_size, 3)
            else:
                outputs[name] = output_data.reshape(batch_size)
        
        return outputs
    
    def infer_image(
        self,
        rays_o: np.ndarray,
        rays_d: np.ndarray,
        H: int,
        W: int,
        batch_size: int = 4096
    ) -> Dict[str, np.ndarray]:
        num_rays = rays_o.shape[0]
        all_outputs = {}
        
        for i in range(0, num_rays, batch_size):
            end = min(i + batch_size, num_rays)
            batch_rays_o = rays_o[i:end]
            batch_rays_d = rays_d[i:end]
            
            outputs = self.infer(batch_rays_o, batch_rays_d)
            
            for key, val in outputs.items():
                if key not in all_outputs:
                    all_outputs[key] = []
                all_outputs[key].append(val)
        
        for key in all_outputs:
            all_outputs[key] = np.concatenate(all_outputs[key], axis=0)
            if 'rgb' in key:
                all_outputs[key] = all_outputs[key].reshape(H, W, 3)
            else:
                all_outputs[key] = all_outputs[key].reshape(H, W)
        
        return all_outputs
    
    def cleanup(self):
        if self.stream:
            del self.stream
        for inp in self.inputs:
            del inp['device']
            del inp['host']
        for out in self.outputs:
            del out['device']
            del out['host']
        if self.context:
            del self.context
        if self.engine:
            del self.engine


class PyTorchInferenceEngine:
    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.model.eval()
    
    @torch.no_grad()
    def infer(self, rays_o: np.ndarray, rays_d: np.ndarray) -> Dict[str, np.ndarray]:
        rays_o_tensor = torch.from_numpy(rays_o).float().to(self.device)
        rays_d_tensor = torch.from_numpy(rays_d).float().to(self.device)
        
        outputs = self.model(rays_o_tensor, rays_d_tensor)
        
        for key in outputs:
            outputs[key] = outputs[key].cpu().numpy()
        
        return outputs
    
    @torch.no_grad()
    def infer_image(
        self,
        rays_o: np.ndarray,
        rays_d: np.ndarray,
        H: int,
        W: int,
        batch_size: int = 4096
    ) -> Dict[str, np.ndarray]:
        num_rays = rays_o.shape[0]
        all_outputs = {}
        
        for i in range(0, num_rays, batch_size):
            end = min(i + batch_size, num_rays)
            batch_rays_o = rays_o[i:end]
            batch_rays_d = rays_d[i:end]
            
            outputs = self.infer(batch_rays_o, batch_rays_d)
            
            for key, val in outputs.items():
                if key not in all_outputs:
                    all_outputs[key] = []
                all_outputs[key].append(val)
        
        for key in all_outputs:
            all_outputs[key] = np.concatenate(all_outputs[key], axis=0)
            if 'rgb' in key:
                all_outputs[key] = all_outputs[key].reshape(H, W, 3)
            else:
                all_outputs[key] = all_outputs[key].reshape(H, W)
        
        return all_outputs
