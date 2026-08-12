from pathlib import Path
from typing import Sequence

from ..libllaisys import DeviceType


class Qwen2:
    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        try:
            import torch
            from transformers import AutoModelForCausalLM
        except ImportError as exc:
            raise RuntimeError(
                "Qwen2 inference requires torch and transformers to be installed"
            ) from exc

        model_path = Path(model_path)
        self._torch = torch
        self._device = device
        if device == DeviceType.CPU:
            device_map = torch.device("cpu")
        elif device == DeviceType.NVIDIA:
            device_map = torch.device("cuda:0")
        else:
            raise ValueError(f"Unsupported device type: {device}")

        self._model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            trust_remote_code=True,
        )
        self._model.eval()

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):
        input_ids = self._torch.tensor(
            [list(inputs)],
            dtype=self._torch.long,
            device=self._model.device,
        )
        kwargs = {
            "top_k": top_k,
            "top_p": top_p,
            "temperature": temperature,
        }
        if max_new_tokens is not None:
            kwargs["max_new_tokens"] = max_new_tokens

        with self._torch.no_grad():
            outputs = self._model.generate(input_ids, **kwargs)

        return outputs[0].tolist()
