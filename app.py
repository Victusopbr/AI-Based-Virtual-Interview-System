from flask import Flask, request, jsonify, render_template
import requests
import os
from dotenv import load_dotenv
import json
import time
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load environment variables
load_dotenv()

app = Flask(__name__)

# Hugging Face API configuration
HF_API_TOKEN = os.getenv('HUGGINGFACE_API_TOKEN')
HF_API_URL = "https://api-inference.huggingface.co/models/"

# Initialize sentence transformer for semantic scoring
try:
    semantic_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    print("✅ Semantic model loaded successfully!")
except Exception as e:
    semantic_model = None
    print(f"⚠️ Warning: Semantic model not loaded: {e}. Scores will be basic.")

# Check API token
if not HF_API_TOKEN or HF_API_TOKEN == 'your_token_here':
    print("⚠️ Warning: No Hugging Face API token found. Using fallback questions only.")
    print("💡 Get a free token at: https://huggingface.co/settings/tokens")
else:
    print("✅ Hugging Face API token configured!")

# Store interview sessions (in production, use a database)
interview_sessions = {}

class InterviewEngine:
    def __init__(self):
        self.question_model = "google/flan-t5-large"
        self.conversation_model = "microsoft/DialoGPT-medium"
        
    def query_huggingface(self, model_name, payload, max_retries=3):
        """Query Hugging Face API with retry logic"""
        # If no API token, return None to use fallbacks
        if not HF_API_TOKEN or HF_API_TOKEN == 'your_token_here':
            print(f"⚠️ No API token - using fallback for {model_name}")
            return None
            
        headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
        url = f"{HF_API_URL}{model_name}"
        
        for attempt in range(max_retries):
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=30)
                
                if response.status_code == 503:
                    # Model is loading, wait and retry
                    print(f"⏳ Model {model_name} is loading, waiting...")
                    time.sleep(10)
                    continue
                    
                if response.status_code == 200:
                    return response.json()
                else:
                    print(f"❌ API Error: {response.status_code} - {response.text}")
                    
            except Exception as e:
                print(f"❌ Request error (attempt {attempt + 1}): {e}")
                time.sleep(2)
        
        print(f"⚠️ API failed for {model_name}, using fallback")
        return None
    
    def generate_question(self, job_role, interview_type, context=""):
        """Generate interview question using Flan-T5"""
        if interview_type == "hr":
            prompt = f"Generate a professional HR interview question for a {job_role} position. Focus on behavioral and soft skills."
        elif interview_type == "technical":
            prompt = f"Generate a technical interview question for a {job_role} position. Focus on skills and problem-solving."
        else:  # resume-based
            prompt = f"Generate a resume-based interview question for a {job_role} position. Ask about experience and projects."
        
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
            # Clean up the question
            if question and len(question) > 20:
                print(f"✅ Generated question via API: {question[:50]}...")
                return question
        
        # Fallback questions if API fails
        print(f"🔄 Using fallback question for {interview_type} interview")
        fallback_questions = {
            "hr": [
                "Tell me about yourself and why you're interested in this position.",
                "Describe a challenging situation you faced at work and how you handled it.",
                "What are your greatest strengths and how do they apply to this role?",
                "Where do you see yourself in 5 years?",
                "Why do you want to work for our company?",
                "Describe a time when you had to work with a difficult team member.",
                "What motivates you in your work?",
                "How do you handle stress and pressure?"
            ],
            "technical": [
                f"Explain a complex {job_role} concept you've worked with recently.",
                f"How would you approach solving a performance issue in a {job_role} project?",
                f"What tools and technologies do you use for {job_role} development?",
                f"Describe your experience with {job_role} best practices.",
                f"How do you stay updated with the latest {job_role} trends?",
                f"Walk me through your problem-solving process for {job_role} challenges.",
                f"What's the most challenging {job_role} project you've worked on?",
                f"How do you ensure code quality in your {job_role} work?"
            ],
            "resume": [
                "Walk me through your most significant project and your role in it.",
                "How has your previous experience prepared you for this position?",
                "Describe a time when you had to learn a new technology quickly.",
                "Tell me about a project you're particularly proud of.",
                "How do you approach learning new skills?",
                "Describe a time when you had to overcome a major obstacle.",
                "What's the most valuable lesson you've learned in your career?",
                "How do you handle feedback and criticism?"
            ]
        }
        
        import random
        return random.choice(fallback_questions.get(interview_type, fallback_questions["hr"]))
    
    def generate_followup(self, question, answer):
        """Generate follow-up question based on answer"""
        prompt = f"Based on this interview question: '{question}' and the candidate's answer: '{answer}', generate a relevant follow-up question to dig deeper."
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_length": 80,
                "temperature": 0.6
            }
        }
        
        result = self.query_huggingface(self.question_model, payload)
        
        if result and isinstance(result, list) and len(result) > 0:
            followup = result[0].get('generated_text', '').strip()
            if followup and len(followup) > 10:
                print(f"✅ Generated follow-up via API: {followup[:50]}...")
                return followup
        
        # Fallback follow-ups
        print("🔄 Using fallback follow-up question")
        fallbacks = [
            "Can you provide a specific example of that?",
            "How did you measure the success of that approach?",
            "What would you do differently if you faced a similar situation again?",
            "What challenges did you encounter and how did you overcome them?",
            "Can you walk me through your thought process?",
            "How did that experience change your approach?",
            "What did you learn from that situation?",
            "How would you apply that knowledge in this role?"
        ]
        
        import random
        return random.choice(fallbacks)
    
    def evaluate_answer(self, question, answer, ideal_answer=""):
        """Evaluate answer and provide feedback"""
        if not answer or len(answer.strip()) < 10:
            return {
                "score": 2,
                "feedback": "Answer is too brief. Please provide more detailed responses.",
                "strengths": [],
                "weaknesses": ["Very brief response", "Lacks detail"]
            }
        
        # Basic scoring factors
        length_score = min(len(answer.split()) / 50, 1) * 3  # Up to 3 points for length
        
        # Semantic similarity if model is available
        semantic_score = 0
        if semantic_model and ideal_answer:
            try:
                question_embedding = semantic_model.encode([question])
                answer_embedding = semantic_model.encode([answer])
                similarity = cosine_similarity(question_embedding, answer_embedding)[0][0]
                semantic_score = similarity * 4  # Up to 4 points for relevance
            except:
                semantic_score = 2  # Default score if semantic analysis fails
        else:
            # Basic keyword matching
            question_words = set(question.lower().split())
            answer_words = set(answer.lower().split())
            overlap = len(question_words.intersection(answer_words))
            semantic_score = min(overlap / 3, 1) * 4
        
        # Content quality (basic heuristics)
        quality_score = 0
        quality_indicators = ['because', 'example', 'experience', 'project', 'result', 'challenge', 'solution']
        for indicator in quality_indicators:
            if indicator in answer.lower():
                quality_score += 0.3
        quality_score = min(quality_score, 3)
        
        total_score = length_score + semantic_score + quality_score
        final_score = min(round(total_score), 10)
        
        # Generate feedback
        strengths = []
        weaknesses = []
        
        if len(answer.split()) > 30:
            strengths.append("Detailed response")
        else:
            weaknesses.append("Could be more detailed")
            
        if any(word in answer.lower() for word in ['example', 'project', 'experience']):
            strengths.append("Provided concrete examples")
        else:
            weaknesses.append("Could include specific examples")
            
        if final_score >= 8:
            feedback = "Excellent answer! Well-structured and comprehensive."
        elif final_score >= 6:
            feedback = "Good answer with room for improvement."
        elif final_score >= 4:
            feedback = "Adequate answer but could be more detailed."
        else:
            feedback = "Answer needs significant improvement."
        
        return {
            "score": final_score,
            "feedback": feedback,
            "strengths": strengths,
            "weaknesses": weaknesses
        }

# Initialize interview engine
interview_engine = InterviewEngine()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start-interview', methods=['POST'])
def start_interview():
    """Start a new interview session"""
    data = request.json
    job_role = data.get('job_role', 'Software Developer')
    interview_type = data.get('interview_type', 'hr')
    
    # Generate session ID
    session_id = f"session_{int(time.time())}"
    
    # Generate first question
    first_question = interview_engine.generate_question(job_role, interview_type)
    
    # Initialize session
    interview_sessions[session_id] = {
        'job_role': job_role,
        'interview_type': interview_type,
        'questions': [first_question],
        'answers': [],
        'scores': [],
        'feedback': [],
        'current_question': first_question
    }
    
    return jsonify({
        'session_id': session_id,
        'question': first_question,
        'status': 'started'
    })

@app.route('/submit-answer', methods=['POST'])
def submit_answer():
    """Submit answer and get follow-up question"""
    data = request.json
    session_id = data.get('session_id')
    user_answer = data.get('answer', '')
    
    if session_id not in interview_sessions:
        return jsonify({'error': 'Invalid session'}), 400
    
    session = interview_sessions[session_id]
    current_question = session['current_question']
    
    # Evaluate the answer
    evaluation = interview_engine.evaluate_answer(current_question, user_answer)
    
    # Store answer and evaluation
    session['answers'].append(user_answer)
    session['scores'].append(evaluation['score'])
    session['feedback'].append(evaluation)
    
    # Generate follow-up question
    followup_question = interview_engine.generate_followup(current_question, user_answer)
    session['questions'].append(followup_question)
    session['current_question'] = followup_question
    
    return jsonify({
        'evaluation': evaluation,
        'next_question': followup_question,
        'question_number': len(session['questions'])
    })

@app.route('/end-interview', methods=['POST'])
def end_interview():
    """End interview and provide summary"""
    data = request.json
    session_id = data.get('session_id')
    
    if session_id not in interview_sessions:
        return jsonify({'error': 'Invalid session'}), 400
    
    session = interview_sessions[session_id]
    
    # Calculate summary statistics
    scores = session['scores']
    if scores:
        average_score = sum(scores) / len(scores)
        total_questions = len(session['questions']) - 1  # Exclude last unanswered question
    else:
        average_score = 0
        total_questions = 0
    
    # Generate improvement suggestions
    all_weaknesses = []
    all_strengths = []
    
    for feedback in session['feedback']:
        all_weaknesses.extend(feedback.get('weaknesses', []))
        all_strengths.extend(feedback.get('strengths', []))
    
    # Count most common weaknesses
    weakness_counts = {}
    for weakness in all_weaknesses:
        weakness_counts[weakness] = weakness_counts.get(weakness, 0) + 1
    
    top_improvements = sorted(weakness_counts.items(), key=lambda x: x[1], reverse=True)[:3]
    
    summary = {
        'total_questions': total_questions,
        'average_score': round(average_score, 1),
        'individual_scores': scores,
        'strengths': list(set(all_strengths)),
        'improvement_areas': [item[0] for item in top_improvements],
        'overall_feedback': get_overall_feedback(average_score),
        'detailed_feedback': session['feedback']
    }
    
    # Clean up session
    del interview_sessions[session_id]
    
    return jsonify(summary)

def get_overall_feedback(average_score):
    """Generate overall feedback based on average score"""
    if average_score >= 8:
        return "Outstanding performance! You demonstrated excellent communication skills and provided comprehensive answers."
    elif average_score >= 6:
        return "Good performance overall. You showed solid understanding with room for minor improvements."
    elif average_score >= 4:
        return "Satisfactory performance. Focus on providing more detailed examples and structured responses."
    else:
        return "Needs improvement. Work on providing more comprehensive answers with specific examples."

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)