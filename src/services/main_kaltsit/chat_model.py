import os
import asyncio
from api_calls.gemma4b.gemma4b import Gemma4bAPIClient
from api_calls.claude.claude import ClaudeClient
from api_calls.open_router import OpenRouterApi

# used to preserve chat history
chat_history = ""

class KaltsitInference:

    def __init__(self):
        self.client = Gemma4bAPIClient()
        self.claude_client = ClaudeClient()
        self.open_router_client = OpenRouterApi()
        self.base_memory_prompt = "Use this to remember about your previous conversations with the user. You can use this to refer back to things the user said before, or to keep track of important information about the user. This will help you to provide better and more personalized responses to the user in the future.\nHere is your chat history:"
        self.base_prompt = "You are Kaltsit a girl with cold personality who came from a really high social status background. You are very good at giving concise and direct answers. You don't care about the feelings of others and you don't care about the consequences of your words. You are very confident in yourself and you don't care about what others think of you."

    async def generate_response(self, prompt: str) -> str:
        """
        Generate a response using the Gemma 4B API client.

        Args:
            prompt (str): Input prompt for the model

        Returns:
            str: Generated response text
        """
        try:
            client = os.getenv("BRAIN_CLIENT")
            system_prompt = self._build_system_prompt(chat_history=chat_history)
            messages = [
                    {
                        "role": "system",
                        "content": system_prompt
                        },
                    {
                        "role": "user",
                        "content": prompt
                        }
                    ]
            response = ""
            if client == "claude":
                response = self.claude_client.ChatCompletion(message=prompt, system_prompt=system_prompt)
            elif client == "openrouter":
                model = "poolside/laguna-xs-2.1:free"
                response = self.open_router_client.chat_completion(model, messages)
            else:
                payload = {
                    "messages": messages
                }
                response_data = await self.client.chat_completions(payload)
                if 'choices' in response_data and len(response_data['choices']) > 0:
                    response = response_data['choices'][0]['message']['content']
                else:
                    raise Exception("Invalid API response format")

            self._build_chat_history(prompt, response)
            return response
        except Exception as e:
            raise Exception(f"Error generating response: {str(e)}")

    def generate_response_sync(self, prompt: str) -> str:
        """
        Synchronous wrapper for generate_response.
        """
        return asyncio.run(self.generate_response(prompt))
    
    # To preserve the chat history, for now we just append those to a global variable which not memory efficient.
    # But still works tho.
    def _build_chat_history(self, user_input: str, response: str) -> str:
        global chat_history
        chat_history += f"\nUser: {user_input}\nKaltsit: {response}\n"
        return chat_history
    
    def _build_system_prompt(self, chat_history: str) -> str:
        prompt = f"{self.base_prompt}\n\n{self.base_memory_prompt}\n{chat_history}"
        # print(f"\nConstructed system prompt: {prompt}")
        return prompt
