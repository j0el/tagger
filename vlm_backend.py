"""Local VLM caption generation via Ollama."""
from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from typing import Optional


DEFAULT_CAPTION_PROMPT = """\
Write one natural sentence describing this photo.
{people_clause}
{location_clause}
If you see an animal or bird, identify the specific species (e.g. the exact bird or animal name, not just 'bird' or 'animal').
Start the sentence directly — do not begin with 'The image shows', 'A photo of', 'This is', or 'In this image'.\
"""


class OllamaVLM:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout: int = 120,
        temperature: float = 0.3,
        api: str = "ollama",
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        # "ollama" = Ollama /api/chat; "openai" = llama-server /v1/chat/completions.
        # The direct llama-server path exists because Ollama refuses to offload
        # the qwen2.5-vl vision encoder on shared-memory iGPUs (CPU CLIP was the
        # pipeline bottleneck at ~14s/image); llama-server with the Vulkan
        # backend runs it on the 890M at ~2x total caption speed.
        self.api = api

    def is_available(self) -> bool:
        probe = "/api/tags" if self.api == "ollama" else "/health"
        try:
            req = urllib.request.Request(f"{self.base_url}{probe}", method="GET")
            with urllib.request.urlopen(req, timeout=5):
                return True
        except Exception:
            return False

    def caption(
        self,
        image_bytes: bytes,
        people_names: list[str],
        location: Optional[str] = None,
        prompt_template: str = DEFAULT_CAPTION_PROMPT,
    ) -> Optional[str]:
        """Generate a caption for the image.

        Injects known people names into the prompt so the VLM can use them.
        Returns None on failure — caller should keep the existing description.
        """
        b64 = base64.b64encode(image_bytes).decode()

        if people_names:
            names_str = ", ".join(people_names)
            people_clause = (
                f"The people in this photo are: {names_str}. "
                f"Include their name(s) naturally in your sentence — do NOT output just a name alone."
            )
        else:
            people_clause = ""

        location_clause = (
            f"The photo was taken in {location} (from GPS metadata). "
            f"Work the place name into the sentence naturally when it fits (e.g. the city or landmark region); "
            f"do not invent more specific locations than the image supports."
            if location else ""
        )
        prompt = prompt_template.format(
            people_clause=people_clause, location_clause=location_clause).strip()
        # Collapse blank line left by empty people_clause
        prompt = "\n".join(line for line in prompt.splitlines() if line.strip())

        if self.api == "openai":
            path = "/v1/chat/completions"
            body = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url",
                             "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    }
                ],
                "max_tokens": 160,
                "temperature": self.temperature,
            }
        else:
            path = "/api/chat"
            body = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [b64],
                    }
                ],
                "stream": False,
                # Keep the model resident: the default 5m keep_alive made Ollama
                # unload + reload the ~5GB model whenever classification between
                # caption batches took longer than 5 minutes.
                "keep_alive": -1,
                "options": {"temperature": self.temperature},
            }

        data = json.dumps(body).encode()
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                result = json.loads(resp.read())
            if self.api == "openai":
                text = result.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
            else:
                text = result.get("message", {}).get("content", "").strip()
            return text or None
        except urllib.error.HTTPError as exc:
            body_text = exc.read().decode(errors="replace") if exc.fp else ""
            raise RuntimeError(f"VLM HTTP {exc.code}: {body_text}") from exc
        except Exception:
            return None
