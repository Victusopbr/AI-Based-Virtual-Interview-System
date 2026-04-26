# AI-Based Virtual Interview System

A complete virtual interview system powered by Hugging Face free APIs.

## Features
- AI Interviewer with HR/Technical/Resume-based interviews
- Real-time question generation and follow-ups
- Answer evaluation with feedback and scoring
- Chat-style interface
- Semantic similarity scoring

## Tech Stack
- **Frontend**: HTML + CSS + JavaScript
- **Backend**: Python + Flask
- **AI Models**: Hugging Face Inference API (Free Tier)
- **Deployment**: Hugging Face Spaces or Render

## Setup Instructions

### 1. Clone and Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Get Hugging Face API Token
1. Go to https://huggingface.co/settings/tokens
2. Create a new token (read access)
3. Copy the token

### 3. Configure Environment
Create a `.env` file:
```
HUGGINGFACE_API_TOKEN=your_token_here
```

### 4. Run the Application
```bash
python app.py
```

Visit `http://localhost:5000` to start interviewing!

## API Endpoints
- `POST /start-interview` - Start new interview
- `POST /submit-answer` - Submit answer and get follow-up
- `POST /end-interview` - End interview and get summary

## Models Used
- **Question Generation**: google/flan-t5-large
- **Conversation**: microsoft/DialoGPT-medium
- **Semantic Scoring**: sentence-transformers/all-MiniLM-L6-v2

## Deployment
Deploy for free on Hugging Face Spaces or Render.com