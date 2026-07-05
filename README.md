# Employee Engagement Survey Analytics & Sentiment Insights

A portfolio project for **People Analytics / People Insights Data Scientist** roles.

This project simulates an employee listening and engagement survey program similar to what HR analytics teams work with. It includes:

- synthetic employee engagement survey data
- quantitative survey analysis
- qualitative open-text feedback analysis
- rule-based sentiment analysis
- TF-IDF + K-Means topic discovery
- department-level people insights
- Power BI-ready CSV outputs
- Streamlit dashboard
- AI-assisted development friendly project structure
- reproducible pipeline and basic tests

## Why this project is relevant

This project is designed to match internship tasks involving:

- employee listening
- survey analytics
- people analytics
- sentiment analysis
- data wrangling with Python
- dashboarding
- stakeholder communication
- actionable HR recommendations
- qualitative and quantitative analysis
- AI-augmented workflows
- Git/GitHub collaboration

## Project structure

```text
employee_engagement_people_insights/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── generate_survey_data.py
│   ├── preprocess.py
│   ├── sentiment_topics.py
│   ├── analytics.py
│   └── build_outputs.py
│
├── data/
│   ├── raw/
│   │   └── employee_survey_raw.csv
│   └── processed/
│       └── employee_survey_clean.csv
│
├── outputs/
│   ├── engagement_summary_by_department.csv
│   ├── engagement_summary_by_role_level.csv
│   ├── sentiment_topic_summary.csv
│   ├── improvement_recommendations.csv
│   └── executive_summary.md
│
├── notebooks/
│   └── README.md
│
└── tests/
    └── test_pipeline.py
```

## Setup

```bash
python -m venv .venv
```

### Windows

```bash
.venv\Scripts\activate
```

### macOS / Linux

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the full pipeline

```bash
python -m src.generate_survey_data
python -m src.build_outputs
```

This creates:

- `data/raw/employee_survey_raw.csv`
- `data/processed/employee_survey_clean.csv`
- `outputs/engagement_summary_by_department.csv`
- `outputs/engagement_summary_by_role_level.csv`
- `outputs/sentiment_topic_summary.csv`
- `outputs/improvement_recommendations.csv`
- `outputs/executive_summary.md`

## Run the dashboard

```bash
streamlit run app.py
```

## Run tests

```bash
pytest
```

## What the project does

### 1. Generates survey data

The project creates synthetic employee survey responses with fields such as:

- department
- role level
- region
- tenure
- engagement score
- manager support
- workload balance
- psychological safety
- belonging
- career growth
- recognition
- wellbeing
- enablement
- open-text feedback

### 2. Cleans and validates data

The preprocessing step:

- standardizes column names
- removes duplicate IDs
- validates score ranges
- handles missing values
- creates engagement categories
- derives risk flags

### 3. Analyses quantitative survey results

The analytics module creates:

- engagement summaries by department
- engagement summaries by role level
- high-risk group identification
- score averages
- low-score percentages
- response counts

### 4. Analyses open-text comments

The NLP module:

- classifies sentiment
- extracts keywords
- detects recurring themes
- clusters comments into topics
- creates topic summaries

### 5. Creates recommendations

The recommendation engine converts patterns into stakeholder-friendly action suggestions.

Example:

> If workload balance is low and negative workload comments are frequent, recommend workload review, staffing analysis, and manager enablement.

## Power BI usage

You can import these files into Power BI:

- `data/processed/employee_survey_clean.csv`
- `outputs/engagement_summary_by_department.csv`
- `outputs/engagement_summary_by_role_level.csv`
- `outputs/sentiment_topic_summary.csv`
- `outputs/improvement_recommendations.csv`

Suggested dashboard pages:

1. Executive Overview
2. Engagement by Department
3. Sentiment and Open Text Themes
4. Risk Groups
5. Recommendations and Actions

## Interview talking points

You can explain this project like this:

> I built a people analytics prototype that simulates an employee engagement survey program. It combines quantitative score analysis with qualitative feedback analysis. I used Python for data wrangling, rule-based sentiment analysis, TF-IDF and clustering for topic discovery, and created Power BI-ready outputs plus a Streamlit dashboard. The goal was not only to analyse survey data but to translate feedback into actionable HR recommendations.

## Responsible analytics notes

This project uses synthetic data only. In a real employee listening program, survey analysis must consider:

- privacy
- anonymity thresholds
- bias in open-text interpretation
- responsible use of sentiment analysis
- careful communication of results
- avoiding individual-level performance judgement
