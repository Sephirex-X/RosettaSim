try:
    from .language_model.traffic_qwen import (
        TrafficLLMConfig as _TrafficLLMConfig,
        TrafficLLMforCausalLM as _TrafficLLMforCausalLM,
    )

    TrafficLLMConfig = _TrafficLLMConfig
    TrafficLLMforCausalLM = _TrafficLLMforCausalLM
    __all__ = ["TrafficLLMforCausalLM", "TrafficLLMConfig"]
except ImportError:
    __all__ = []
