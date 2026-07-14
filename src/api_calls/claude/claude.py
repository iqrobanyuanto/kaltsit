import os
from anthropic import Anthropic


class ClaudeClient:
    def __init__(self):
        api_key = os.getenv("CLAUDE_API_KEY")
        self.__client = Anthropic(
                api_key=api_key
                )

    def ChatCompletion(self, message: str, system_prompt: str) -> str:
        message = self.__client.messages.create(
                system=system_prompt,
                messages=[
                    {"role": "user", "content": message}
                    ],
                model="claude-haiku-4-5-20251001",
                max_tokens=1024,
                )

        for block in message.content:
            if block.type == "text":
                return block.text
