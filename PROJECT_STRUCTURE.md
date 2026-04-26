# AI Interview System - Project Structure

```
ai-interview-system/
├── 📄 app.py                    # Main Flask application
├── 📄 requirements.txt          # Python dependencies
├── 📄 .env.example             # Environment variables template
├── 📄 setup.py                 # Automated setup script
├── 📄 test_api.py              # API testing script
├── 📄 README.md                # Main documentation
├── 📄 PROJECT_STRUCTURE.md     # This file
│
├── 📁 templates/
│   └── 📄 index.html           # Main UI template
│
├── 📁 static/
│   ├── 📄 style.css            # UI styling
│   └── 📄 script.js            # Frontend JavaScript
│
└── 📁 deployment/
    ├── 📄 render.yaml          # Render.com config
    └── 📄 huggingface_spaces.py # HF Spaces setup guide
```

## 🔧 Core Components

### Backend (app.py)
- **InterviewEngine Class**: Handles AI model interactions
- **API Endpoints**: RESTful endpoints for interview flow
- **Hugging Face Integration**: Uses free tier APIs
- **Session Management**: In-memory session storage
- **Semantic Scoring**: Answer evaluation with similarity matching

### Frontend (HTML/CSS/JS)
- **Responsive Design**: Works on desktop and mobile
- **Chat Interface**: Real-time conversation UI
- **Progress Tracking**: Question counter and score display
- **Interactive Elements**: Smooth animations and feedback

### AI Models Used
1. **google/flan-t5-large**: Question generation and follow-ups
2. **microsoft/DialoGPT-medium**: Conversation context (fallback)
3. **sentence-transformers/all-MiniLM-L6-v2**: Semantic similarity scoring

## 🚀 Quick Start

1. **Setup**: `python setup.py`
2. **Configure**: Edit `.env` with your HF token
3. **Run**: `python app.py`
4. **Test**: Visit `http://localhost:5000`

## 📊 Features Implemented

✅ **Core Requirements**
- AI Interviewer with personality
- HR/Technical/Resume interview types
- Question generation with Hugging Face
- Real-time answer evaluation
- Scoring system (1-10)
- Feedback with strengths/weaknesses

✅ **Technical Stack**
- Frontend: HTML + CSS + JavaScript
- Backend: Python + Flask
- AI: Hugging Face free APIs only
- No paid services used

✅ **UI Features**
- Chat-style interface
- Real-time feedback display
- Progress tracking
- Responsive design
- Professional styling

✅ **API Endpoints**
- `/start-interview`: Initialize session
- `/submit-answer`: Process responses
- `/end-interview`: Generate summary

✅ **Bonus Features**
- Semantic similarity scoring
- Detailed feedback system
- Interview difficulty adaptation
- Export-ready results format

## 🔄 Interview Flow

1. **Setup**: User selects job role and interview type
2. **Start**: AI generates first question based on context
3. **Conversation**: User answers → AI evaluates → AI asks follow-up
4. **Evaluation**: Real-time scoring and feedback
5. **Summary**: Comprehensive results with improvement suggestions

## 🎯 Scoring Algorithm

- **Length Score** (30%): Response completeness
- **Semantic Score** (40%): Relevance to question
- **Quality Score** (30%): Content indicators (examples, experience, etc.)

## 🚀 Deployment Options

### Option 1: Hugging Face Spaces (Recommended)
- Free hosting
- Automatic scaling
- Built-in GPU access
- Easy setup with provided config

### Option 2: Render.com
- Free tier available
- Simple deployment
- Custom domain support
- Configuration file included

## 🔧 Customization

### Adding New Interview Types
1. Update `generate_question()` method in `InterviewEngine`
2. Add new option in HTML select element
3. Create specific prompts for the new type

### Modifying AI Models
1. Change model names in `InterviewEngine.__init__()`
2. Adjust prompt templates for different models
3. Update scoring logic if needed

### Enhancing UI
1. Modify `static/style.css` for styling changes
2. Update `static/script.js` for new interactions
3. Extend `templates/index.html` for new features

## 🐛 Troubleshooting

### Common Issues
1. **API Token Error**: Check `.env` file configuration
2. **Model Loading**: Wait for HF models to load (503 errors)
3. **Slow Responses**: Free tier has rate limits
4. **CORS Issues**: Ensure proper headers in production

### Performance Tips
1. Use model caching for faster responses
2. Implement request queuing for high traffic
3. Add database for persistent sessions
4. Use CDN for static assets in production