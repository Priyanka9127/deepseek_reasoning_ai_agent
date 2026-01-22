# DeepSeek Reasoning AI Agent

A Python-based AI agent powered by DeepSeek's reasoning capabilities with vector database integration using Chroma.

## Features

- Advanced reasoning capabilities using DeepSeek models
- Vector database integration with Chroma for semantic search
- Modular and extensible architecture

## Project Structure

```
deepseek_reasoning_ai_agent/
├── deepseek_reasoning_ai_agent.py  # Main application file
├── requirements.txt                 # Project dependencies
├── chroma_db/                      # Vector database storage
└── README.md                       # This file
```

## Installation

1. Clone or download this project
2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the application:
```bash
python deepseek_reasoning_ai_agent.py
```

## Dependencies

See `requirements.txt` for the complete list of dependencies. Key packages include:
- DeepSeek API libraries
- Chroma for vector database operations
- Other supporting libraries

## Configuration

Create a `.env` file in the root directory for any required API keys or configuration:
```
DEEPSEEK_API_KEY=your_key_here
```

## Database

Vector embeddings are stored in `chroma_db/` directory. This is automatically managed by the application.

## Development

To modify the project:
1. Update code in `deepseek_reasoning_ai_agent.py`
2. Install new dependencies and update `requirements.txt` as needed
3. Test changes thoroughly before committing

## License

[Add your license information here]

## Contributing

[Add contribution guidelines here]
