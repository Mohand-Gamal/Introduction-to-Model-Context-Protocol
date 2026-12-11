import os
from google import genai
from google.genai import types


class Gemini:
    def __init__(self, model: str, api_key: str | None = None):
        key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in (
            "1",
            "true",
        )
        if use_vertex:
            self.client = genai.Client(vertexai=True, api_key=key)
        else:
            self.client = genai.Client(api_key=key)
        self.model = model

    def add_user_message(self, messages: list[types.Content], message):
        if isinstance(message, types.Content):
            messages.append(message)
        elif isinstance(message, list):
            parts = [
                p if isinstance(p, types.Part) else types.Part.from_text(text=str(p))
                for p in message
            ]
            messages.append(types.Content(role="user", parts=parts))
        else:
            messages.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=str(message))],
                )
            )

    def add_assistant_message(self, messages: list[types.Content], message):
        if isinstance(message, types.GenerateContentResponse):
            if message.candidates and message.candidates[0].content:
                messages.append(message.candidates[0].content)
        elif isinstance(message, types.Content):
            messages.append(message)
        else:
            messages.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=str(message))],
                )
            )

    def has_tool_calls(self, message: types.GenerateContentResponse) -> bool:
        return bool(message.function_calls)

    def text_from_message(self, message: types.GenerateContentResponse) -> str:
        if not message.candidates or not message.candidates[0].content:
            return ""
        parts = message.candidates[0].content.parts or []
        return "\n".join(
            part.text
            for part in parts
            if part.text is not None and not getattr(part, "thought", False)
        )

    def chat(
        self,
        messages: list[types.Content],
        system: str | None = None,
        temperature: float = 1.0,
        stop_sequences: list[str] | None = None,
        tools: list[types.Tool] | None = None,
        thinking: bool = False,
        thinking_budget: int = 1024,
    ) -> types.GenerateContentResponse:
        config_kwargs: dict = {
            "max_output_tokens": 8000,
            "temperature": temperature,
        }

        if stop_sequences:
            config_kwargs["stop_sequences"] = stop_sequences

        if thinking:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=thinking_budget
            )

        if tools:
            config_kwargs["tools"] = tools
            config_kwargs["automatic_function_calling"] = (
                types.AutomaticFunctionCallingConfig(disable=True)
            )

        if system:
            config_kwargs["system_instruction"] = system

        return self.client.models.generate_content(
            model=self.model,
            contents=messages,
            config=types.GenerateContentConfig(**config_kwargs),
        )
