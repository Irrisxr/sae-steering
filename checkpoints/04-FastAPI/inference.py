import json
import os
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path
from threading import Lock

from fastapi import HTTPException

from catalog import Dataset
from schemas import ForwardRead, ForwardRequest, Inference, Tone


class Gemma:
    def __init__(self, data: Dataset):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна.")
        torch.manual_seed(42)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_float32_matmul_precision("highest")
        self.data = data
        self.device = torch.device("cuda:0")
        self.dtype = {
            "torch.float16": torch.float16,
            "torch.bfloat16": torch.bfloat16,
            "torch.float32": torch.float32,
        }[data.dtype]
        options = {"revision": data.revision, "token": os.getenv("HF_TOKEN")}
        self.tokenizer = AutoTokenizer.from_pretrained(data.model, **options)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                data.model, **options, dtype=self.dtype, attn_implementation="eager"
            )
            .to(self.device)
            .eval()
        )
        eos = self.model.generation_config.eos_token_id
        self.generation = GenerationConfig(
            disable_compile=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=[eos] if isinstance(eos, int) else list(eos),
        )

    @lru_cache(maxsize=2)
    def direction(self, target: Tone):
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open

        feature = self.data.features[target]

        def download(filename: str) -> str:
            return hf_hub_download(
                self.data.sae,
                f"{feature.sae_id}/{filename}",
                revision=self.data.sae_revision,
                token=os.getenv("HF_TOKEN"),
            )

        config = json.loads(Path(download("config.json")).read_bytes())
        if (
            config["model_name"] != self.data.model
            or config["hf_hook_point_out"] != f"model.layers.{feature.layer}.output"
            or config["type"] != "sae"
        ):
            raise ValueError("Конфигурация SAE не соответствует Gemma.")
        with safe_open(download("params.safetensors"), framework="pt") as weights:
            decoder = weights.get_slice("w_dec")
            if decoder.get_shape() != [16384, self.model.config.hidden_size]:
                raise ValueError("Неверный размер декодера SAE.")
            index = feature.feature_id
            vector = decoder[index : index + 1, :].squeeze(0).float().to(self.device)
        if not abs(vector.norm().item() - 1) < 0.01:
            raise ValueError("Вектор SAE не нормирован.")
        return (vector * feature.alpha).to(self.dtype)

    @contextmanager
    def steer(self, target: Tone):
        feature = self.data.features[target]
        delta = self.direction(target)
        layer = self.model.get_submodule(f"model.layers.{feature.layer}")
        calls = 0

        def hook(module, inputs, output):
            nonlocal calls
            calls += 1
            hidden = output[0] if isinstance(output, tuple) else output
            edited = hidden.clone()
            edited[:, -1:, :] = hidden[:, -1:, :] + delta.to(hidden)
            return (edited, *output[1:]) if isinstance(output, tuple) else edited

        with layer.register_forward_hook(hook):
            yield lambda: calls

    def generate(self, request: ForwardRequest) -> ForwardRead:
        import torch

        text = request.prompt
        if request.method == "prompting":
            text += " " + self.data.instructions[request.target]
        inputs = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)
        steering = request.method == "steering"
        hook = self.steer(request.target) if steering else nullcontext()
        with torch.inference_mode(), hook as call_count:
            result = self.model.generate(
                **inputs,
                generation_config=self.generation,
                use_model_defaults=False,
                max_new_tokens=request.max_new_tokens,
            )
        ids = result[0, inputs["input_ids"].shape[1] :].tolist()
        if call_count is not None and call_count() != len(ids):
            raise RuntimeError("Число вызовов хука не совпало с числом токенов.")
        return ForwardRead(
            model=self.data.model,
            model_revision=self.data.revision,
            method=request.method,
            target=None if request.method == "baseline" else request.target,
            feature=self.data.features[request.target] if steering else None,
            text=self.tokenizer.decode(ids, skip_special_tokens=True).strip(),
            n_tokens=len(ids),
            hit_limit=len(ids) == request.max_new_tokens
            and ids[-1] not in self.generation.eos_token_id,
        )


class InferenceService:
    def __init__(self):
        self.lock = Lock()
        self.model: Gemma | None = None
        self.state: Inference = (
            "idle"
            if os.getenv("INFERENCE_ENABLED", "").lower() in {"1", "true"}
            else "disabled"
        )

    def generate(self, request: ForwardRequest, data: Dataset) -> ForwardRead:
        if self.state == "disabled":
            raise HTTPException(
                503, "Генерация отключена. Задайте INFERENCE_ENABLED=1."
            )
        # Хук меняет общий слой, поэтому блокировка нужна и для обычных ответов.
        with self.lock:
            try:
                if self.model is None:
                    self.state = "loading"
                    self.model = Gemma(data)
                answer = self.model.generate(request)
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
                self.state = "error"
                raise HTTPException(
                    503, "Проверьте CUDA, веса Gemma и SAE, доступ HF_TOKEN."
                ) from exc
            self.state = "ready"
            return answer


inference = InferenceService()
