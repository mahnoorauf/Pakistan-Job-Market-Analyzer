# Pakistan Job Market Analyzer 🇵🇰

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Llama%203.1%20via%20Groq-black)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

An AI-powered web app that analyzes Pakistan's job market using real Rozee.pk data. Built as a portfolio project combining data science, machine learning, and LLM integration.

**[Live Demo →](https://pakistan-job-market-analyzer-hawmxzdnrv2y2kk9itgmwn.streamlit.app)**

---

## Features

### 📈 Market Overview Dashboard
- Job count, salary stats, and city coverage at a glance
- Top 10 hiring cities and functional areas
- In-demand skills, career level breakdown, job type distribution
- Salary distribution histograms and box plots by city

### 💰 Salary Predictor
- Input your experience, city, career level, and skills
- Get an instant salary range prediction with a visual gauge
- See how your expected salary compares to the full market
- Benchmarks: median salary by city and career level

### 🤖 AI Career Advisor
- Chat with an LLM grounded in real Pakistan job market data
- Ask about skills to learn, salary expectations, city comparisons, career transitions
- Answers cite actual numbers from the dataset (not generic advice)
- Powered by Llama 3.1 via Groq (free)

---

## 🧠 How the AI Career Advisor stays grounded

A general-purpose LLM knows very little about Pakistani salaries and tends to make up confident numbers. To prevent that, the advisor doesn't let the model rely on its own memory:

1. **Build a market summary from the dataset** (`src/llm_advisor.py`): total listings, salary range, median and mean, the top 10 cities and functional areas with job counts and median salaries, median salary by career level, the top 25 skills, top job titles, education requirements and job types.
2. **Inject it into the system prompt** and instruct the model to cite actual numbers from the data, give ranges for salaries, and say plainly when the data doesn't cover something.
3. **Send the conversation** to `llama-3.1-8b-instant` on Groq (fast and free), with the full chat history so follow-up questions keep their context.

The result is advice like *"median salary for this level in Lahore is PKR X"* instead of generic career tips.

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Data | Pandas, NumPy |
| ML | Scikit-learn (Random Forest) |
| Visualization | Plotly |
| App | Streamlit |
| LLM | Groq API (Llama 3.1) |
| Deployment | Streamlit Community Cloud |

---

## Dataset

**RozeePK-Jobs-2024.csv** — 1,059 job listings scraped from Rozee.pk in 2024  
Fields: Job title, salary, location, functional area, career level, required skills, education, experience

After cleaning: 678 rows with salary data, 367 rows with all features for ML training.

---

## ML Model

**Random Forest Regressor** trained to predict monthly salary (PKR)

- Features: years of experience, career level (ordinal encoded), top 25 skills (multi-hot), city (one-hot, top 8 + Other)
- Train/test split: 80/20
- MAE: ~PKR 19,600 | R²: 0.22 | 5-fold CV R²: 0.23

The R² reflects genuine salary variance in the market — many roles in the same city/level pay differently based on company and negotiation, which no model can capture from job posting data alone.

---

## Run Locally

```bash
git clone https://github.com/mahnoorauf/Pakistan-Job-Market-Analyzer.git
cd Pakistan-Job-Market-Analyzer
pip install -r requirements.txt
streamlit run app.py
```

For the AI Career Advisor, get a free Groq API key at [console.groq.com](https://console.groq.com), then copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste your key in. You can also enter the key in the app's sidebar. The real `secrets.toml` is git-ignored, so your key is never committed.

---

## Project Structure

```
├── app.py                   # Streamlit app (3 pages)
├── requirements.txt
├── .streamlit/
│   └── secrets.toml.example # Template for your Groq API key
├── data/
│   ├── raw/                 # Original CSV from Rozee.pk
│   └── processed/           # Cleaned data (jobs_cleaned.csv)
├── models/
│   └── salary_predictor.pkl # Trained Random Forest model bundle
├── notebooks/
│   ├── EDA.ipynb            # Exploratory data analysis
│   └── salary_predictor.ipynb  # Model training pipeline
└── src/
    └── llm_advisor.py       # Market context builder + Groq chat
```

---

## Author

**[Mahnoor Rauf](https://mahnoor-rauf.vercel.app)**, Data Science student at FAST-NUCES Lahore · [GitHub](https://github.com/mahnoorauf) · [LinkedIn](https://linkedin.com/in/mahnoor-rauf-572891347)  
