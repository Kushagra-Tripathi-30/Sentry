# Sentry — AI-Based Smart Attendance Monitoring System

## Setup

cd backend

python3 -m venv venv

venv/Scripts/activate

pip install -r requirements.txt

uvicorn main:app --reload --port 8000

cd ../frontend

python3 -m http.server 5500

Open `http://localhost:5500` in your browser. Allow camera access when prompted
