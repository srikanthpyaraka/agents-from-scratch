"""
LocalLLM - A simple wrapper around llama-cpp-python.

Optimized version with GPU/Metal acceleration support.
"""

from shared.llama_logging import disable_llama_logging
from llama_cpp import Llama
import platform
import os

disable_llama_logging()

class LocalLLM:
    """
    A minimal wrapper for local LLM inference using llama.cpp.
    
    Optimized with GPU/Metal acceleration for faster inference.
    """
    
    def __init__(
        self,
        model_path: str,
        temperature: float = 0.2,
        max_tokens: int = 500,
        n_ctx: int = 2048,
        n_threads: int = None,
        use_gpu: bool = True  # Enable GPU/Metal by default
    ):
        """
        Initialize the local LLM with performance optimizations.
        
        Args:
            model_path: Path to the GGUF model file
            temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative)
            max_tokens: Maximum tokens to generate per response
            n_ctx: Context window size
            n_threads: Number of CPU threads (None = auto-detect)
            use_gpu: Enable GPU/Metal acceleration (macOS Apple Silicon)
        """
        # Auto-detect thread count if not provided
        if n_threads is None:
            n_threads = int(os.cpu_count() or 4)
        
        # Build initialization kwargs
        llama_kwargs = {
            "model_path": model_path,
            "temperature": temperature,
            "n_ctx": n_ctx,
            "verbose": False,
            "n_threads": n_threads,
        }
        
        # Enable Metal GPU acceleration on macOS (Apple Silicon)
        if use_gpu and platform.system() == "Darwin":
            try:
                # -1 means use all available GPU layers
                llama_kwargs["n_gpu_layers"] = -1
                print("✓ Metal GPU acceleration enabled")
            except Exception as e:
                print(f"⚠ Metal GPU not available: {e}")
                print("  Falling back to CPU")
        
        # Initialize the model
        print(f"Loading model: {model_path}")
        print(f"  Context size: {n_ctx}")
        print(f"  CPU threads: {n_threads}")
        if use_gpu and platform.system() == "Darwin":
            print(f"  GPU layers: {llama_kwargs.get('n_gpu_layers', 0)}")
        
        self.llm = Llama(**llama_kwargs)
        self.max_tokens = max_tokens
        print("✓ Model loaded successfully\n")
    
    def generate(self, prompt: str, temperature: float = None, stop: list[str] = None, max_tokens: int = None) -> str:
        """
        Generate text from a prompt.
        
        Args:
            prompt: The input text prompt
            temperature: Optional temperature override
            stop: Optional list of stop sequences
            max_tokens: Optional max_tokens override (for shorter responses)
            
        Returns:
            Generated text as a string
        """
        kwargs = {
            "prompt": prompt,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
            "stop": stop if stop is not None else ["</s>", "\n\n", "User:", "Assistant:"],
        }
        
        if temperature is not None:
            kwargs["temperature"] = temperature
        
        response = self.llm(**kwargs)
        return response["choices"][0]["text"].strip()