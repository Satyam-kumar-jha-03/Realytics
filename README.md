<div align="center">
  <img src="../main/frontend/logo.png" alt="REALYTICS Logo" width="160" />
  <h1>REALYTICS</h1>
  <p><strong>Enterprise AI-Powered Content Authentication & Deepfake Detection Platform</strong></p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/Flask-Backend-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask" />
    <img src="https://img.shields.io/badge/TensorFlow%20%2F%20Keras-ConvNeXt-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow/Keras" />
    <img src="https://img.shields.io/badge/OpenCV-Video%20Forensics-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
    <img src="https://img.shields.io/badge/Gemini%20AI-Explainability-4285F4?style=for-the-badge&logo=google&logoColor=white" alt="Gemini API" />
  </p>
</div>

---

## Overview

**REALYTICS** is a full-stack forensic detection platform engineered to identify synthetic and AI-generated content across **images, videos, and text**. Built with a hardened Flask backend, a Keras/ConvNeXt deep learning pipeline, and a glassmorphic cyber-enterprise web interface, REALYTICS delivers real-time authenticity verdicts backed by SHA-256 file integrity hashing, automated Gemini AI forensic explanations, and a human-in-the-loop retraining pipeline.

---

## Key Features

### Multi-Modal AI Detection Engine
- **Image Forensics (`ConvNeXt`):** Evaluates RGB visual inputs using bicubic tensor resizing and ConvNeXt preprocessing to distinguish real photography from synthetic/deepfake imagery with class probability breakdowns.
- **In-Memory Video Frame Sampling (`OpenCV`):** Extracts and analyzes video frames directly in memory without disk I/O overhead, applying adaptive sampling intervals, duration caps, and odd-count majority voting to prevent tie verdicts.
- **Linguistic & Stylometric Text Analysis:** Evaluates sentence length variance, lexical diversity, and formal-to-informal vocabulary ratios to detect LLM-generated prose.
- **Explainable AI (`Google Gemini`):** Generates concise, human-readable forensic explanations detailing visual cues (lighting, edge consistency, texture artifacts) or syntactic patterns behind every verdict.

### Enterprise Frontend & UX
- **Glassmorphic Cyber Design System:** Features a custom HTML5 canvas neural-network particle background (`bg-animation.js`), dark/light theme persistence, and responsive layouts across landing (`homes.html`), workspace (`home.html`), and analytics (`dashboard.html`) views.
- **Interactive Analytics Dashboard:** Filter history by media type, verdict (`AI` vs. `Human`), date range, or filename; inspect expandable AI explanations; and perform bulk CSV exports or deletions.
- **Profile & Security Controls (`profile-features.js`):** Includes rate-limited custom avatar uploads stored locally, keyboard shortcuts (`Ctrl+Enter`, `Ctrl+D`, `Ctrl+Shift+E`), and client-side copy/context-menu protections.

### Hardened Backend & Active Learning
- **JWT Authentication & Demo Mode:** Secure registration and login with password strength validation, role-based access control (`analyst`, `lead_analyst`, `admin`), and an instant demo session (`analyst@realytics.io`).
- **Defense-in-Depth File Validation:** Verifies file extensions, inspects binary headers via `python-magic` MIME detection, enforces payload size limits, computes SHA-256 checksums, and supports optional **ClamAV** malware scanning.
- **Sliding-Window Rate Limiting & Security Headers:** Thread-safe rate limiters on authentication and inference routes alongside `X-Content-Type-Options`, `X-Frame-Options`, `X-XSS-Protection`, and `Referrer-Policy` headers.
- **Human-in-the-Loop Retraining:** Captures user thumbs-up/down feedback and automatically dispatches background model retraining (`retrain.py`) once corrected label thresholds are met.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | HTML5, CSS3 (Glassmorphism / Custom Tokens), Vanilla JS, HTML5 Canvas, Font Awesome 6 |
| **Backend** | Python 3.12+, Flask, Flask-CORS, Flask-SQLAlchemy, Werkzeug |
| **Machine Learning** | TensorFlow, Keras (`ConvNeXt`), OpenCV (`cv2`), NumPy, Pillow |
| **AI Explanations** | Google Generative AI (`gemini-pro` / configurable via `GEMINI_MODEL`) |
| **Database & Auth** | SQLite / SQLAlchemy ORM, JWT (`auth2.py`), SHA-256 Hashing |
| **Security** | `python-magic` MIME inspection, Optional `pyclamd` (ClamAV), Sliding-Window Rate Limiter |

---

## Project Structure

```text
Realytics/
├── app2.py                   # Main Flask application, inference engine & REST APIs
├── auth2.py                  # Password hashing, strength validation & JWT utilities
├── config2.py                # Environment variables, paths, MIME allowlists & thresholds
├── retrain.py                # Automated active-learning model retraining script
├── models/
│   └── image_classifier.keras # Trained ConvNeXt deepfake detection model
├── uploads/                  # Temporary/stored media payloads for analysis
└── frontend/                 # Static web assets
    ├── homes.html            # Enterprise landing page, live demo & FAQ
    ├── home.html             # Multi-modal upload & analysis workspace
    ├── dashboard.html        # Historical analytics, filtering & bulk CSV export
    ├── login.html            # Split-screen user sign-in portal
    ├── register.html         # Account creation with live password strength meter
    ├── style-enhancement.css # Global glassmorphism & cyber design system
    ├── bg-animation.js       # Interactive neural-network canvas particle engine
    ├── profile-features.js   # Avatar upload rate limiter & copy/context protections
    └── logo.png              # REALYTICS brand emblem
```

---

## Getting Started

### 1. Prerequisites
- **Python 3.12+**
- **libmagic** system library (required by `python-magic`):
  - **Ubuntu/Debian:** `sudo apt-get install libmagic1`
  - **macOS:** `brew install libmagic`
  - **Windows:** `pip install python-magic-bin`
- *(Optional)* **ClamAV** daemon for real-time antivirus stream scanning.

### 2. Installation
```bash
git clone https://github.com/Satyam-kumar-jha-03/Realytics.git
cd Realytics

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# Install Python dependencies
pip install flask flask-cors flask-sqlalchemy werkzeug python-magic numpy pillow opencv-python tensorflow keras google-generativeai pyclamd
```

### 3. Configuration
Configure your environment or update `config2.py` with your deployment settings:
```bash
export SECRET_KEY="your-secure-jwt-secret"
export DATABASE_URI="sqlite:///realytics.db"
export GEMINI_API_KEY="your-google-gemini-api-key"
export DEMO_MODE="False"          # Set to True to run without .keras model weights
export CLAMAV_ENABLED="False"     # Set to True if ClamAV daemon is running
```
> **Note:** Place your trained `image_classifier.keras` file inside the `models/` directory. If the model file is absent, the predictor automatically engages fallback/demo mode so the application remains operational.

### 4. Running the Application
```bash
python app2.py
```
The server starts on `http://0.0.0.0:5000`. Open `http://localhost:5000` in your browser.

---

## API Reference

### Authentication
| Method | Endpoint | Auth | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/auth/register` | Public | Register a new analyst account and receive a JWT token. |
| `POST` | `/auth/login` | Public | Authenticate credentials (rate-limited to 10 req/min per IP). |
| `POST` | `/auth/demo-login` | Public | Start an instant guest session (`analyst@realytics.io`). |
| `GET` | `/auth/me` | Bearer | Retrieve current authenticated user profile and role. |
| `POST` | `/auth/logout` | Public | Clear active server session. |

### Forensics & History
| Method | Endpoint | Auth | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/analyze` | Bearer | Analyze an uploaded `image`, `video`, or `text` payload. |
| `GET` | `/explain/<analysis_id>` | Bearer | Fetch or generate a Gemini AI forensic explanation for a record. |
| `GET` | `/history` | Bearer | Retrieve up to 100 recent analyses for the logged-in user. |
| `DELETE` | `/analysis/<analysis_id>` | Bearer | Delete a specific analysis record and its stored media file. |
| `POST` | `/feedback` | Bearer | Submit `up`/`down` feedback and trigger retraining if threshold is met. |
| `GET` | `/health` | Public | Check model initialization status, fallback state, and prediction metrics. |

---

## Keyboard Shortcuts

- **`Ctrl + Enter`**: Trigger text analysis immediately from the text input tab.
- **`Ctrl + D`**: Navigate directly to the Analytics Dashboard.
- **`Ctrl + Shift + E`**: Export all filtered dashboard records to CSV.
- **`Esc`**: Close active modals or mobile navigation drawers.

---

## License

This project is developed by **Satyam Kumar Jha** (`@Satyam-kumar-jha-03`). All rights reserved.
