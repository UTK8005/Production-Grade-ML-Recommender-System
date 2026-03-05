"""Inference optimization module with ONNX and Triton support."""
import logging
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import time

import numpy as np
import torch

logger = logging.getLogger(__name__)


class ONNXOptimizer:
    """Optimize and run inference with ONNX models."""
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        execution_provider: str = "CPUExecutionProvider"
    ):
        self.model_path = model_path
        self.execution_provider = execution_provider
        self.session = None
        self._input_name = None
        self._is_loaded = False
    
    def convert_from_pytorch(
        self,
        pytorch_model: torch.nn.Module,
        output_path: str,
        input_shape: Tuple[int, int] = (1, 100),
        opset_version: int = 14
    ) -> str:
        """Convert PyTorch model to ONNX format."""
        logger.info(f"Converting PyTorch model to ONNX: {output_path}")
        
        try:
            import onnx
            import onnxruntime as ort
        except ImportError:
            raise ImportError("onnx and onnxruntime are required for ONNX optimization")
        
        # Create dummy input
        dummy_input = torch.randn(*input_shape)
        
        # Export to ONNX
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.onnx.export(
            pytorch_model,
            dummy_input,
            str(output_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
        
        # Verify model
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)
        
        logger.info(f"Model converted and verified: {output_path}")
        return str(output_path)
    
    def load(self, model_path: Optional[str] = None) -> None:
        """Load ONNX model for inference."""
        model_path = model_path or self.model_path
        
        if model_path is None:
            raise ValueError("No model path provided")
        
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("onnxruntime is required for ONNX inference")
        
        # Configure session options
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session_options.intra_op_num_threads = 4
        session_options.inter_op_num_threads = 2
        
        # Create inference session
        self.session = ort.InferenceSession(
            model_path,
            sess_options=session_options,
            providers=[self.execution_provider]
        )
        
        self._input_name = self.session.get_inputs()[0].name
        self._is_loaded = True
        
        logger.info(f"ONNX model loaded: {model_path}, provider: {self.execution_provider}")
    
    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """Run inference with ONNX model."""
        if not self._is_loaded:
            raise RuntimeError("Model not loaded")
        
        # Ensure correct input shape
        if len(input_data.shape) == 1:
            input_data = input_data.reshape(1, -1)
        
        # Run inference
        outputs = self.session.run(None, {self._input_name: input_data.astype(np.float32)})
        
        return outputs[0]
    
    def predict_batch(self, inputs: List[np.ndarray], batch_size: int = 32) -> List[np.ndarray]:
        """Run batched inference."""
        results = []
        
        for i in range(0, len(inputs), batch_size):
            batch = np.stack(inputs[i:i + batch_size])
            batch_result = self.predict(batch)
            results.extend(batch_result)
        
        return results
    
    def benchmark(
        self,
        input_shape: Tuple[int, int] = (32, 100),
        num_iterations: int = 100
    ) -> Dict[str, float]:
        """Benchmark inference latency."""
        if not self._is_loaded:
            raise RuntimeError("Model not loaded")
        
        dummy_input = np.random.randn(*input_shape).astype(np.float32)
        
        # Warmup
        for _ in range(10):
            self.predict(dummy_input)
        
        # Benchmark
        latencies = []
        for _ in range(num_iterations):
            start = time.perf_counter()
            self.predict(dummy_input)
            latencies.append((time.perf_counter() - start) * 1000)  # ms
        
        return {
            'mean_latency_ms': np.mean(latencies),
            'p50_latency_ms': np.percentile(latencies, 50),
            'p95_latency_ms': np.percentile(latencies, 95),
            'p99_latency_ms': np.percentile(latencies, 99),
            'std_latency_ms': np.std(latencies)
        }


class TritonClient:
    """Client for Triton Inference Server."""
    
    def __init__(
        self,
        server_url: str = "localhost:8001",
        model_name: str = "recommendation_model"
    ):
        self.server_url = server_url
        self.model_name = model_name
        self._client = None
        self._is_connected = False
    
    def connect(self) -> None:
        """Connect to Triton server."""
        try:
            import tritonclient.grpc as grpcclient
        except ImportError:
            raise ImportError("tritonclient is required for Triton inference")
        
        self._client = grpcclient.InferenceServerClient(url=self.server_url)
        self._is_connected = self._client.is_server_live()
        
        logger.info(f"Connected to Triton server: {self.server_url}")
    
    def is_ready(self) -> bool:
        """Check if model is ready."""
        if not self._is_connected:
            return False
        
        try:
            return self._client.is_model_ready(self.model_name)
        except Exception:
            return False
    
    def predict(
        self,
        input_data: np.ndarray,
        input_name: str = "input",
        output_name: str = "output"
    ) -> np.ndarray:
        """Run inference through Triton server."""
        if not self._is_connected:
            self.connect()
        
        import tritonclient.grpc as grpcclient
        
        # Prepare input
        inputs = [grpcclient.InferInput(input_name, input_data.shape, "FP32")]
        inputs[0].set_data_from_numpy(input_data.astype(np.float32))
        
        # Prepare output
        outputs = [grpcclient.InferRequestedOutput(output_name)]
        
        # Run inference
        response = self._client.infer(
            model_name=self.model_name,
            inputs=inputs,
            outputs=outputs
        )
        
        return response.as_numpy(output_name)
    
    def get_model_config(self) -> Dict[str, Any]:
        """Get model configuration from Triton server."""
        if not self._is_connected:
            self.connect()
        
        config = self._client.get_model_config(self.model_name)
        return config
    
    def get_server_stats(self) -> Dict[str, Any]:
        """Get server statistics."""
        if not self._is_connected:
            self.connect()
        
        return self._client.get_inference_statistics()


class ModelQuantizer:
    """Quantize models for faster inference."""
    
    @staticmethod
    def quantize_onnx(
        input_path: str,
        output_path: str,
        per_channel: bool = False
    ) -> str:
        """Quantize ONNX model to INT8."""
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
        except ImportError:
            raise ImportError("onnxruntime-tools required for quantization")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        quantize_dynamic(
            input_path,
            str(output_path),
            weight_type=QuantType.QUInt8 if not per_channel else QuantType.QInt8
        )
        
        logger.info(f"Model quantized: {output_path}")
        return str(output_path)
    
    @staticmethod
    def quantize_pytorch(
        model: torch.nn.Module,
        calibration_data: Optional[np.ndarray] = None
    ) -> torch.nn.Module:
        """Apply dynamic quantization to PyTorch model."""
        quantized_model = torch.quantization.quantize_dynamic(
            model,
            {torch.nn.Linear},
            dtype=torch.qint8
        )
        
        logger.info("PyTorch model quantized")
        return quantized_model


class InferenceOptimizer:
    """Unified interface for inference optimization."""
    
    def __init__(self, backend: str = "onnx"):
        self.backend = backend
        self._optimizer = None
        
        if backend == "onnx":
            self._optimizer = ONNXOptimizer()
        elif backend == "triton":
            self._optimizer = TritonClient()
        else:
            raise ValueError(f"Unknown backend: {backend}")
    
    def load(self, model_path: str) -> None:
        """Load optimized model."""
        if isinstance(self._optimizer, ONNXOptimizer):
            self._optimizer.load(model_path)
        elif isinstance(self._optimizer, TritonClient):
            self._optimizer.connect()
    
    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """Run optimized inference."""
        return self._optimizer.predict(input_data)
    
    def benchmark(self, **kwargs) -> Dict[str, float]:
        """Benchmark inference performance."""
        if hasattr(self._optimizer, 'benchmark'):
            return self._optimizer.benchmark(**kwargs)
        return {}


def export_model_to_onnx(
    pytorch_model: torch.nn.Module,
    output_path: str,
    input_shape: Tuple[int, int] = (1, 100),
    quantize: bool = False
) -> str:
    """Export PyTorch model to ONNX with optional quantization."""
    optimizer = ONNXOptimizer()
    
    # Convert to ONNX
    onnx_path = optimizer.convert_from_pytorch(
        pytorch_model,
        output_path,
        input_shape=input_shape
    )
    
    # Optionally quantize
    if quantize:
        quantized_path = str(Path(onnx_path).with_suffix(".quantized.onnx"))
        ModelQuantizer.quantize_onnx(onnx_path, quantized_path)
        return quantized_path
    
    return onnx_path
