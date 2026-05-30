import aiohttp

class Gemma4bAPIClient:
    def __init__(self):
        """
        Initialize the Gemma 4B API client.

        Args:
            base_url (str): Base URL for the API server
            timeout (int): Request timeout in seconds
        """
        self.base_url = "https://panda-fit-forcibly.ngrok-free.app"
        self.chat_completions_url = f"{self.base_url}/v1/chat/completions"
        self.timeout = aiohttp.ClientTimeout(total=30)

    async def chat_completions(self, payload: dict[str, list[dict[str, str]]]) -> str:
        """
        Generate a response from Gemma 4B model via API.

        Args:
            prompt (str): Input prompt for the model

        Returns:
            str: Generated response text
        """

        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            async with session.post(
                self.chat_completions_url,
                json=payload,
                headers={"Content-Type": "application/json"}
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    return data
                else:
                    raise Exception(f"API error: {response.status} - {await response.text()}")
