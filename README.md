# Kaltsit AI Agent

An AI agent capable of speaking with users, built with Python.

## Features

- Voice input via speech recognition
- AI responses using OpenAI GPT
- Text-to-speech output
- Conversational interface

## Setup

1. Install dependencies:
   ```bash
   pip install -e .
   ```

2. Set up OpenAI API key:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

3. Run the agent:
   ```bash
   kaltsit
   ```

## Requirements

- Python 3.8+
- OpenAI API key
- Microphone for voice input
- Speakers for voice output

## Development

To run in development mode:
```bash
python -m src.main
```