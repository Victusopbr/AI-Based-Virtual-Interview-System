#!/usr/bin/env python3
"""
Test script for the AI Interview System API
Run this to test all endpoints without the frontend
"""

import requests
import json
import time

# Configuration
BASE_URL = "http://localhost:5000"
TEST_DATA = {
    "job_role": "Python Developer",
    "interview_type": "technical"
}

def test_api():
    print("🧪 Testing AI Interview System API")
    print("=" * 50)
    
    # Test 1: Start Interview
    print("\n1️⃣ Testing /start-interview")
    try:
        response = requests.post(f"{BASE_URL}/start-interview", json=TEST_DATA)
        if response.status_code == 200:
            data = response.json()
            session_id = data.get('session_id')
            question = data.get('question')
            print(f"✅ Success! Session ID: {session_id}")
            print(f"📝 First Question: {question}")
        else:
            print(f"❌ Failed: {response.status_code} - {response.text}")
            return
    except Exception as e:
        print(f"❌ Error: {e}")
        return
    
    # Test 2: Submit Answer
    print("\n2️⃣ Testing /submit-answer")
    test_answer = "I have 3 years of experience with Python. I've worked on web applications using Flask and Django, built REST APIs, and have experience with data analysis using pandas and numpy. I'm passionate about clean code and test-driven development."
    
    try:
        response = requests.post(f"{BASE_URL}/submit-answer", json={
            "session_id": session_id,
            "answer": test_answer
        })
        if response.status_code == 200:
            data = response.json()
            evaluation = data.get('evaluation', {})
            next_question = data.get('next_question')
            print(f"✅ Success!")
            print(f"📊 Score: {evaluation.get('score', 'N/A')}/10")
            print(f"💬 Feedback: {evaluation.get('feedback', 'N/A')}")
            print(f"📝 Next Question: {next_question}")
        else:
            print(f"❌ Failed: {response.status_code} - {response.text}")
            return
    except Exception as e:
        print(f"❌ Error: {e}")
        return
    
    # Test 3: Submit Another Answer
    print("\n3️⃣ Testing second answer")
    test_answer2 = "In my last project, I optimized a slow database query by adding proper indexing and restructuring the query logic. This reduced response time from 3 seconds to 200ms, improving user experience significantly."
    
    try:
        response = requests.post(f"{BASE_URL}/submit-answer", json={
            "session_id": session_id,
            "answer": test_answer2
        })
        if response.status_code == 200:
            data = response.json()
            evaluation = data.get('evaluation', {})
            print(f"✅ Success!")
            print(f"📊 Score: {evaluation.get('score', 'N/A')}/10")
            print(f"💬 Feedback: {evaluation.get('feedback', 'N/A')}")
        else:
            print(f"❌ Failed: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    # Test 4: End Interview
    print("\n4️⃣ Testing /end-interview")
    try:
        response = requests.post(f"{BASE_URL}/end-interview", json={
            "session_id": session_id
        })
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Success!")
            print(f"📊 Total Questions: {data.get('total_questions', 'N/A')}")
            print(f"📈 Average Score: {data.get('average_score', 'N/A')}/10")
            print(f"💬 Overall Feedback: {data.get('overall_feedback', 'N/A')}")
            
            if data.get('strengths'):
                print(f"💪 Strengths: {', '.join(data['strengths'])}")
            if data.get('improvement_areas'):
                print(f"📈 Improvements: {', '.join(data['improvement_areas'])}")
        else:
            print(f"❌ Failed: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    print("\n" + "=" * 50)
    print("🎉 API Testing Complete!")
    print("\n💡 Next Steps:")
    print("1. Open http://localhost:5000 in your browser")
    print("2. Test the full UI experience")
    print("3. Try different interview types (HR, Technical, Resume)")

if __name__ == "__main__":
    print("Starting API tests in 3 seconds...")
    print("Make sure the Flask app is running (python app.py)")
    time.sleep(3)
    test_api()