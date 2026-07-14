
import os
from openrouter import OpenRouter


class OpenRouterApi:
    def __init__(self):
        api_key = os.getenv("OPEN_ROUTER_API_KEY")
        self.client = OpenRouter(api_key=api_key)

    def chat_completion(self, model, messages):
        response = self.client.chat.send(
                        model=model,
                        messages=messages
                        )

        return response.choices[0].message.content
