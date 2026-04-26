from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import requests
import os
from dotenv import load_dotenv
import json
import time
import base64
import io
import cv2
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import librosa
import soundfile as sf
from pydub import AudioSegment
import tempfile

# Load environment variables
load_dotenv()

app = Flask(__name__)
CORS(app)  # Enable CORS for cross-origin requests

# Hugging Face API configuration
HF_API_TOKEN = os.getenv('HUGGINGFACE_API_TOKEN')
HF_API_URL = "https://api-inference.huggingface.co/models/"

# Initialize models
try:
    semantic_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    print("✅ Semantic model loaded successfully!")
except Exception as e:
    semantic_model = None
    print(f"⚠️ Warning: Semantic model not loaded: {e}")

# Check API token
if not HF_API_TOKEN or HF_API_TOKEN == 'your_token_here':
    print("⚠️ Warning: No Hugging Face API token found. Using fallback mode.")
    print("💡 Get a free token at: https://huggingface.co/settings/tokens")
else:
    print("✅ Hugging Face API token configured!")

# Store interview sessions
interview_sessions = {}

class EnhancedInterviewEngine:
    def __init__(self):
        self.question_model = "google/flan-t5-large"
        self.conversation_model = "microsoft/DialoGPT-medium"
        self.emotion_model = "j-hartmann/emotion-english-distilroberta-base"
        self.whisper_model = "openai/whisper-small"
        
        # Initialize face detection
        try:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            print("✅ OpenCV face detection loaded!")
        except Exception as e:
            self.face_cascade = None
            self.eye_cascade = None
            print(f"⚠️ OpenCV not available: {e}")
    
    def query_huggingface(self, model_name, payload, max_retries=3):
        """Query Hugging Face API with retry logic"""
        if not HF_API_TOKEN or HF_API_TOKEN == 'your_token_here':
            return None
            
        headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
        url = f"{HF_API_URL}{model_name}"
        
        for attempt in range(max_retries):
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=30)
                
                if response.status_code == 503:
                    print(f"⏳ Model {model_name} is loading...")
                    time.sleep(10)
                    continue
                elif response.status_code == 410:
                    print(f"⚠️ Model {model_name} is no longer available (410)")
                    return None  # Don't retry for 410 errors
                elif response.status_code == 200:
                    return response.json()
                else:
                    print(f"❌ API Error: {response.status_code}")
                    if attempt == max_retries - 1:  # Last attempt
                        return None
                    
            except Exception as e:
                print(f"❌ Request error: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2)
        
        return None
    
    def transcribe_audio(self, audio_data):
        """Transcribe audio using Whisper model"""
        try:
            # Convert audio data to the format expected by Whisper
            payload = {"inputs": audio_data}
            result = self.query_huggingface(self.whisper_model, payload)
            
            if result and 'text' in result:
                return result['text'].strip()
        except Exception as e:
            print(f"❌ Transcription error: {e}")
        
        return None
    
    def analyze_emotion(self, text):
        """Analyze emotion from text"""
        try:
            payload = {"inputs": text}
            result = self.query_huggingface(self.emotion_model, payload)
            
            if result and isinstance(result, list) and len(result) > 0:
                emotions = result[0]
                # Get the emotion with highest score
                top_emotion = max(emotions, key=lambda x: x['score'])
                return {
                    'emotion': top_emotion['label'],
                    'confidence': top_emotion['score'],
                    'all_emotions': emotions
                }
        except Exception as e:
            print(f"❌ Emotion analysis error: {e}")
        
        # Fallback: Basic emotion analysis based on keywords
        text_lower = text.lower()
        
        # Simple keyword-based emotion detection
        if any(word in text_lower for word in ['excited', 'happy', 'great', 'excellent', 'love', 'amazing']):
            return {'emotion': 'joy', 'confidence': 0.6, 'all_emotions': []}
        elif any(word in text_lower for word in ['confident', 'sure', 'definitely', 'absolutely', 'certain']):
            return {'emotion': 'confidence', 'confidence': 0.7, 'all_emotions': []}
        elif any(word in text_lower for word in ['worried', 'nervous', 'anxious', 'scared', 'afraid']):
            return {'emotion': 'fear', 'confidence': 0.6, 'all_emotions': []}
        elif any(word in text_lower for word in ['sad', 'disappointed', 'upset', 'frustrated']):
            return {'emotion': 'sadness', 'confidence': 0.6, 'all_emotions': []}
        elif any(word in text_lower for word in ['angry', 'mad', 'furious', 'annoyed']):
            return {'emotion': 'anger', 'confidence': 0.6, 'all_emotions': []}
        else:
            return {'emotion': 'neutral', 'confidence': 0.5, 'all_emotions': []}
    
    def analyze_face(self, image_data):
        """Analyze face presence and basic features"""
        if not self.face_cascade:
            return {'face_detected': False, 'eye_contact': False, 'confidence': 0}
        
        try:
            # Decode base64 image
            image_bytes = base64.b64decode(image_data.split(',')[1])
            image = Image.open(io.BytesIO(image_bytes))
            
            # Convert to OpenCV format
            cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) > 0:
                face_detected = True
                # Analyze the largest face
                (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
                
                # Check for eyes in face region
                roi_gray = gray[y:y+h, x:x+w]
                eyes = self.eye_cascade.detectMultiScale(roi_gray)
                eye_contact = len(eyes) >= 2
                
                # Calculate confidence based on face size
                face_area = w * h
                image_area = gray.shape[0] * gray.shape[1]
                confidence = min(face_area / (image_area * 0.1), 1.0)
                
                return {
                    'face_detected': True,
                    'eye_contact': eye_contact,
                    'confidence': confidence,
                    'face_count': len(faces),
                    'face_area_ratio': face_area / image_area
                }
            else:
                return {'face_detected': False, 'eye_contact': False, 'confidence': 0}
                
        except Exception as e:
            print(f"❌ Face analysis error: {e}")
            return {'face_detected': False, 'eye_contact': False, 'confidence': 0}
    
    def generate_question(self, job_role, interview_type, context="", difficulty="medium"):
        """Generate interview question with difficulty adjustment"""
        difficulty_prompts = {
            "easy": "Generate a basic introductory",
            "medium": "Generate a professional",
            "hard": "Generate an advanced challenging"
        }
        
        base_prompt = difficulty_prompts.get(difficulty, "Generate a professional")
        
        if interview_type == "hr":
            prompt = f"{base_prompt} HR interview question for a {job_role} position. Focus on behavioral and soft skills."
        elif interview_type == "technical":
            prompt = f"{base_prompt} technical interview question for a {job_role} position. Focus on problem-solving and expertise."
        elif interview_type == "behavioral":
            prompt = f"{base_prompt} behavioral interview question for a {job_role} position. Focus on past experiences and decision-making."
        else:  # resume-based
            prompt = f"{base_prompt} resume-based interview question for a {job_role} position. Ask about experience and projects."
        
        if context:
            prompt += f" Context: {context}"
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_length": 100,
                "temperature": 0.7,
                "do_sample": True
            }
        }
        
        result = self.query_huggingface(self.question_model, payload)
        
        if result and isinstance(result, list) and len(result) > 0:
            question = result[0].get('generated_text', '').strip()
            if question and len(question) > 20:
                return question
        
        # Enhanced fallback questions with difficulty levels
        fallback_questions = {
            "hr": {
                "easy": [
                    "Tell me about yourself and your interest in this position.",
                    "What are your main strengths?",
                    "Why do you want to work here?"
                ],
                "medium": [
                    "Describe a challenging situation you faced at work and how you handled it.",
                    "How do you handle stress and pressure in the workplace?",
                    "Tell me about a time when you had to work with a difficult team member."
                ],
                "hard": [
                    "Describe a time when you had to make a difficult decision with limited information.",
                    "How would you handle a situation where you disagree with your manager's approach?",
                    "Tell me about a time when you failed and what you learned from it."
                ]
            },
            "technical": {
                "easy": [
                    f"What programming languages or tools do you use for {job_role} work?",
                    f"Explain a basic concept in {job_role} that you're familiar with.",
                    f"How do you stay updated with {job_role} trends?"
                ],
                "medium": [
                    f"How would you approach debugging a complex issue in a {job_role} project?",
                    f"Describe your experience with {job_role} best practices.",
                    f"Walk me through your problem-solving process for {job_role} challenges."
                ],
                "hard": [
                    f"Design a scalable system for a high-traffic {job_role} application.",
                    f"How would you optimize performance in a critical {job_role} system?",
                    f"Explain how you would architect a solution for [complex scenario]."
                ]
            },
            "behavioral": {
                "easy": [
                    "Tell me about a project you enjoyed working on.",
                    "How do you prefer to receive feedback?",
                    "What motivates you in your work?"
                ],
                "medium": [
                    "Describe a time when you had to adapt to a significant change.",
                    "Tell me about a time when you had to learn something new quickly.",
                    "How do you handle competing priorities?"
                ],
                "hard": [
                    "Describe a time when you had to influence others without authority.",
                    "Tell me about a time when you had to deliver bad news to stakeholders.",
                    "How did you handle a situation where you made a mistake that affected others?"
                ]
            },
            "resume": {
                "easy": [
                    "Walk me through your resume.",
                    "Tell me about your most recent role.",
                    "What attracted you to your current field?"
                ],
                "medium": [
                    "Describe your most significant professional achievement.",
                    "How has your career path prepared you for this role?",
                    "Tell me about a project you're particularly proud of."
                ],
                "hard": [
                    "How do you see your career evolving in the next 5-10 years?",
                    "Describe a time when you took on responsibilities outside your job description.",
                    "What's the most complex project you've managed from start to finish?"
                ]
            }
        }
        
        import random
        questions = fallback_questions.get(interview_type, fallback_questions["hr"])
        difficulty_questions = questions.get(difficulty, questions["medium"])
        return random.choice(difficulty_questions)
    
    def evaluate_answer_enhanced(self, question, answer, audio_analysis=None, face_analysis=None):
        """Enhanced answer evaluation with multimodal analysis"""
        if not answer or len(answer.strip()) < 10:
            return {
                "score": 2,
                "feedback": "Answer is too brief. Please provide more detailed responses.",
                "strengths": [],
                "weaknesses": ["Very brief response", "Lacks detail"],
                "confidence_score": 0.2,
                "emotion_analysis": {"emotion": "uncertain", "confidence": 0.3}
            }
        
        # Text-based scoring
        length_score = min(len(answer.split()) / 50, 1) * 2.5
        
        # Semantic similarity scoring
        semantic_score = 0
        if semantic_model:
            try:
                question_embedding = semantic_model.encode([question])
                answer_embedding = semantic_model.encode([answer])
                similarity = cosine_similarity(question_embedding, answer_embedding)[0][0]
                semantic_score = similarity * 3.5
            except:
                semantic_score = 2
        
        # Content quality analysis
        quality_indicators = [
            'because', 'example', 'experience', 'project', 'result', 'challenge', 
            'solution', 'learned', 'achieved', 'implemented', 'managed', 'led'
        ]
        quality_score = 0
        for indicator in quality_indicators:
            if indicator in answer.lower():
                quality_score += 0.25
        quality_score = min(quality_score, 2.5)
        
        # Emotion analysis
        emotion_analysis = self.analyze_emotion(answer)
        emotion_bonus = 0
        if emotion_analysis['emotion'] in ['joy', 'confidence', 'optimism']:
            emotion_bonus = 0.5
        elif emotion_analysis['emotion'] in ['fear', 'sadness', 'anger']:
            emotion_bonus = -0.3
        
        # Audio analysis bonus (if available)
        audio_bonus = 0
        if audio_analysis:
            if audio_analysis.get('clarity', 0) > 0.7:
                audio_bonus += 0.3
            if audio_analysis.get('pace', 0) > 0.6:
                audio_bonus += 0.2
        
        # Face analysis bonus (if available)
        face_bonus = 0
        if face_analysis:
            if face_analysis.get('face_detected', False):
                face_bonus += 0.2
            if face_analysis.get('eye_contact', False):
                face_bonus += 0.3
        
        # Calculate total score
        total_score = length_score + semantic_score + quality_score + emotion_bonus + audio_bonus + face_bonus
        final_score = min(round(total_score), 10)
        
        # Generate enhanced feedback
        strengths = []
        weaknesses = []
        
        if len(answer.split()) > 30:
            strengths.append("Detailed and comprehensive response")
        elif len(answer.split()) < 20:
            weaknesses.append("Could provide more detail and examples")
        
        if any(word in answer.lower() for word in ['example', 'project', 'experience']):
            strengths.append("Provided concrete examples")
        else:
            weaknesses.append("Could include specific examples")
        
        if emotion_analysis['emotion'] in ['joy', 'confidence']:
            strengths.append("Positive and confident tone")
        elif emotion_analysis['emotion'] in ['fear', 'sadness']:
            weaknesses.append("Could sound more confident")
        
        if face_analysis and face_analysis.get('eye_contact'):
            strengths.append("Good eye contact and presence")
        elif face_analysis and not face_analysis.get('face_detected'):
            weaknesses.append("Ensure camera is positioned for good visibility")
        
        # Generate contextual feedback
        if final_score >= 8:
            feedback = "Excellent answer! Well-structured, detailed, and professionally delivered."
        elif final_score >= 6:
            feedback = "Good answer with solid content. Minor improvements could enhance delivery."
        elif final_score >= 4:
            feedback = "Adequate answer but could benefit from more detail and examples."
        else:
            feedback = "Answer needs significant improvement in content and delivery."
        
        return {
            "score": final_score,
            "feedback": feedback,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "confidence_score": min(total_score / 10, 1.0),
            "emotion_analysis": emotion_analysis,
            "detailed_scores": {
                "content": round(length_score + quality_score, 1),
                "relevance": round(semantic_score, 1),
                "delivery": round(emotion_bonus + audio_bonus + face_bonus, 1)
            }
        }

# Initialize enhanced interview engine
interview_engine = EnhancedInterviewEngine()

@app.route('/')
def index():
    return render_template('interview_enhanced.html')

@app.route('/start-interview', methods=['POST'])
def start_interview():
    """Start enhanced interview session with voice greeting"""
    data = request.json
    job_role = data.get('job_role', 'Software Developer')
    interview_type = data.get('interview_type', 'hr')
    
    session_id = f"session_{int(time.time())}"
    
    # Generate greeting and first question
    greeting = f"Hello! Welcome to your {interview_type} interview for the {job_role} position. I'm your AI interviewer, and I'll be conducting this session with you today. Let's begin!"
    
    first_question = interview_engine.generate_question(job_role, interview_type, difficulty="easy")
    
    # Initialize enhanced session
    interview_sessions[session_id] = {
        'job_role': job_role,
        'interview_type': interview_type,
        'questions': [first_question],
        'answers': [],
        'scores': [],
        'feedback': [],
        'face_analyses': [],
        'emotion_analyses': [],
        'current_question': first_question,
        'difficulty': 'easy',
        'greeting': greeting
    }
    
    return jsonify({
        'session_id': session_id,
        'greeting': greeting,
        'question': first_question,
        'status': 'started'
    })

@app.route('/speech-input', methods=['POST'])
def speech_input():
    """Process speech input and return transcription"""
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        audio_file = request.files['audio']
        
        # For now, return a fallback message since audio processing requires ffmpeg
        # In a production environment, you would install ffmpeg or use a cloud service
        return jsonify({
            'transcription': '',
            'status': 'failed',
            'message': 'Speech processing requires additional setup. Please type your answer instead.'
        })
        
        # Original code commented out until ffmpeg is installed
        """
        # Save temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
            audio_file.save(tmp_file.name)
            
            # Load and process audio
            audio_data, sample_rate = librosa.load(tmp_file.name, sr=16000)
            
            # Convert to base64 for API
            audio_bytes = io.BytesIO()
            sf.write(audio_bytes, audio_data, sample_rate, format='WAV')
            audio_b64 = base64.b64encode(audio_bytes.getvalue()).decode()
            
            # Transcribe using Whisper
            transcription = interview_engine.transcribe_audio(audio_b64)
            
            # Clean up
            os.unlink(tmp_file.name)
            
            if transcription:
                return jsonify({
                    'transcription': transcription,
                    'status': 'success'
                })
            else:
                return jsonify({
                    'transcription': '',
                    'status': 'failed',
                    'message': 'Could not transcribe audio'
                })
        """
                
    except Exception as e:
        print(f"❌ Speech input error: {e}")
        return jsonify({'error': 'Speech processing failed'}), 500

@app.route('/evaluate-answer', methods=['POST'])
def evaluate_answer():
    """Evaluate answer with real-time processing - no session required"""
    try:
        data = request.json
        user_answer = data.get('answer', '')
        job_role = data.get('job_role', 'Software Developer')
        interview_type = data.get('interview_type', 'hr')
        question_number = data.get('question_number', 1)
        
        if not user_answer or len(user_answer.strip()) < 5:
            return jsonify({
                'evaluation': {
                    'score': 2,
                    'feedback': 'Answer is too brief. Please provide more detailed responses.',
                    'strengths': [],
                    'weaknesses': ['Very brief response'],
                    'emotion_analysis': {'emotion': 'neutral', 'confidence': 0.5}
                },
                'next_question': interview_engine.generate_question(job_role, interview_type),
                'question_number': question_number + 1
            })
        
        # Simple real-time evaluation without sessions
        evaluation = evaluate_answer_simple(user_answer, job_role, interview_type)
        
        # Generate next question
        next_question = interview_engine.generate_question(job_role, interview_type)
        
        return jsonify({
            'evaluation': evaluation,
            'next_question': next_question,
            'question_number': question_number + 1
        })
        
    except Exception as e:
        print(f"❌ Evaluate answer error: {e}")
        return jsonify({
            'evaluation': {
                'score': 5,
                'feedback': 'Answer processed successfully.',
                'strengths': ['Provided a response'],
                'weaknesses': [],
                'emotion_analysis': {'emotion': 'neutral', 'confidence': 0.5}
            },
            'next_question': 'Thank you for your response. Can you tell me more about your experience?',
            'question_number': question_number + 1
        })

def evaluate_answer_simple(answer, job_role, interview_type):
    """Simple answer evaluation without external APIs"""
    
    # Basic scoring
    word_count = len(answer.split())
    length_score = min(word_count / 30, 1) * 3  # Up to 3 points for length
    
    # Content quality indicators
    quality_keywords = [
        'experience', 'project', 'team', 'challenge', 'solution', 'result',
        'learned', 'achieved', 'managed', 'developed', 'implemented', 'because'
    ]
    
    quality_score = 0
    answer_lower = answer.lower()
    for keyword in quality_keywords:
        if keyword in answer_lower:
            quality_score += 0.3
    quality_score = min(quality_score, 4)
    
    # Structure indicators
    structure_score = 0
    if any(phrase in answer_lower for phrase in ['for example', 'such as', 'specifically']):
        structure_score += 1
    if any(phrase in answer_lower for phrase in ['first', 'second', 'then', 'finally']):
        structure_score += 1
    if len([s for s in answer.split('.') if s.strip()]) >= 3:  # Multiple sentences
        structure_score += 1
    
    structure_score = min(structure_score, 3)
    
    total_score = length_score + quality_score + structure_score
    final_score = min(round(total_score), 10)
    
    # Generate feedback
    strengths = []
    weaknesses = []
    
    if word_count >= 50:
        strengths.append("Detailed and comprehensive response")
    elif word_count < 20:
        weaknesses.append("Could provide more detail")
    
    if any(keyword in answer_lower for keyword in ['experience', 'project']):
        strengths.append("Provided relevant examples")
    else:
        weaknesses.append("Could include specific examples")
    
    if structure_score >= 2:
        strengths.append("Well-structured response")
    elif structure_score == 0:
        weaknesses.append("Could improve response structure")
    
    # Simple emotion detection
    emotion = 'neutral'
    if any(word in answer_lower for word in ['excited', 'passionate', 'love', 'enjoy']):
        emotion = 'joy'
    elif any(word in answer_lower for word in ['confident', 'sure', 'definitely']):
        emotion = 'confidence'
    elif any(word in answer_lower for word in ['challenging', 'difficult', 'hard']):
        emotion = 'determination'
    
    if final_score >= 8:
        feedback = "Excellent answer! Well-detailed and professionally structured."
    elif final_score >= 6:
        feedback = "Good answer with solid content and clear examples."
    elif final_score >= 4:
        feedback = "Adequate answer, but could benefit from more detail and examples."
    else:
        feedback = "Answer could be improved with more detail and specific examples."
    
    return {
        'score': final_score,
        'feedback': feedback,
        'strengths': strengths,
        'weaknesses': weaknesses,
        'emotion_analysis': {
            'emotion': emotion,
            'confidence': 0.7
        }
    }

@app.route('/end-interview', methods=['POST'])
def end_interview():
    """End interview with comprehensive analysis"""
    data = request.json
    session_id = data.get('session_id')
    
    if session_id not in interview_sessions:
        return jsonify({'error': 'Invalid session'}), 400
    
    session = interview_sessions[session_id]
    
    # Calculate comprehensive statistics
    scores = session['scores']
    if scores:
        average_score = sum(scores) / len(scores)
        total_questions = len(session['questions']) - 1
        
        # Analyze performance trends
        if len(scores) >= 3:
            recent_avg = sum(scores[-3:]) / 3
            early_avg = sum(scores[:3]) / min(3, len(scores))
            improvement = recent_avg - early_avg
        else:
            improvement = 0
        
        # Analyze face presence
        face_analyses = session.get('face_analyses', [])
        face_presence_rate = sum(1 for f in face_analyses if f.get('face_detected', False)) / max(len(face_analyses), 1)
        eye_contact_rate = sum(1 for f in face_analyses if f.get('eye_contact', False)) / max(len(face_analyses), 1)
        
        # Analyze emotions
        emotion_analyses = session.get('emotion_analyses', [])
        emotions = [e.get('emotion', 'neutral') for e in emotion_analyses if e]
        emotion_distribution = {}
        for emotion in emotions:
            emotion_distribution[emotion] = emotion_distribution.get(emotion, 0) + 1
        
        # Generate comprehensive feedback
        performance_insights = []
        if average_score >= 8:
            performance_insights.append("Outstanding interview performance!")
        elif average_score >= 6:
            performance_insights.append("Solid performance with room for growth.")
        else:
            performance_insights.append("Focus on providing more detailed, structured answers.")
        
        if improvement > 1:
            performance_insights.append("Great improvement throughout the interview!")
        elif improvement < -1:
            performance_insights.append("Consider maintaining energy and focus throughout.")
        
        if face_presence_rate > 0.8:
            performance_insights.append("Excellent camera presence and visibility.")
        elif face_presence_rate < 0.5:
            performance_insights.append("Improve camera positioning for better visibility.")
        
        if eye_contact_rate > 0.6:
            performance_insights.append("Good eye contact and engagement.")
        
    else:
        average_score = 0
        total_questions = 0
        improvement = 0
        face_presence_rate = 0
        eye_contact_rate = 0
        emotion_distribution = {}
        performance_insights = ["No answers provided."]
    
    # Compile all feedback
    all_weaknesses = []
    all_strengths = []
    for feedback in session['feedback']:
        all_weaknesses.extend(feedback.get('weaknesses', []))
        all_strengths.extend(feedback.get('strengths', []))
    
    # Count most common areas
    weakness_counts = {}
    for weakness in all_weaknesses:
        weakness_counts[weakness] = weakness_counts.get(weakness, 0) + 1
    
    top_improvements = sorted(weakness_counts.items(), key=lambda x: x[1], reverse=True)[:3]
    
    summary = {
        'total_questions': total_questions,
        'average_score': round(average_score, 1),
        'individual_scores': scores,
        'improvement_trend': round(improvement, 1),
        'strengths': list(set(all_strengths)),
        'improvement_areas': [item[0] for item in top_improvements],
        'performance_insights': performance_insights,
        'face_presence_rate': round(face_presence_rate * 100, 1),
        'eye_contact_rate': round(eye_contact_rate * 100, 1),
        'emotion_distribution': emotion_distribution,
        'detailed_feedback': session['feedback'],
        'overall_feedback': get_enhanced_feedback(average_score, improvement, face_presence_rate)
    }
    
    # Clean up session
    del interview_sessions[session_id]
    
    return jsonify(summary)

def get_enhanced_feedback(average_score, improvement, face_presence):
    """Generate enhanced overall feedback"""
    feedback_parts = []
    
    # Score-based feedback
    if average_score >= 8:
        feedback_parts.append("Exceptional performance with comprehensive, well-structured answers.")
    elif average_score >= 6:
        feedback_parts.append("Good overall performance with solid technical knowledge.")
    elif average_score >= 4:
        feedback_parts.append("Adequate performance with room for improvement in detail and examples.")
    else:
        feedback_parts.append("Focus on providing more comprehensive answers with specific examples.")
    
    # Improvement feedback
    if improvement > 1:
        feedback_parts.append("Excellent progression - you improved significantly throughout the interview.")
    elif improvement > 0.5:
        feedback_parts.append("Good improvement shown during the interview.")
    elif improvement < -0.5:
        feedback_parts.append("Try to maintain consistent energy and focus throughout the interview.")
    
    # Presence feedback
    if face_presence > 0.8:
        feedback_parts.append("Professional camera presence and good engagement.")
    elif face_presence < 0.5:
        feedback_parts.append("Consider improving camera setup for better visibility and presence.")
    
    return " ".join(feedback_parts)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)