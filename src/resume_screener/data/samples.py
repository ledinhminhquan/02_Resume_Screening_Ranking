"""Built-in synthetic samples for tests, the demo and CI.

These are *fully synthetic* (no real person's data) so they can be committed and
shipped safely. They exercise the agent's different decision branches:
a strong match (SHORTLIST), a weak match (REJECT/REVIEW) and an off-target
profile (REVIEW/CLARIFY).
"""

from __future__ import annotations

from typing import Dict

SAMPLE_JD = """
Senior Machine Learning Engineer (NLP)
We are hiring a Senior ML Engineer with 5+ years of experience to build NLP
systems in production. Required skills: Python, PyTorch, machine learning,
deep learning, NLP, Docker, and AWS. Experience with transformers, FastAPI and
Kubernetes is a strong plus. You will fine-tune large language models, deploy
REST APIs, and own model monitoring.
""".strip()

SAMPLE_RESUMES: Dict[str, str] = {
    "strong_match.txt": """
Jane Doe — Machine Learning Engineer
Summary: ML engineer with 7 years of experience building production NLP systems.
Skills: Python, PyTorch, TensorFlow, NLP, deep learning, machine learning, Docker,
Kubernetes, AWS, FastAPI, scikit-learn, SQL.
Experience:
- Lead ML Engineer, 2019-2026: fine-tuned transformer models for text classification,
  deployed FastAPI microservices on AWS EKS (Kubernetes), set up model monitoring.
- ML Engineer, 2017-2019: built NLP pipelines with spaCy and PyTorch.
Education: M.Sc. Computer Science.
""".strip(),
    "weak_match.txt": """
John Smith — Marketing Coordinator
Summary: Marketing professional with 3 years of experience in campaign management.
Skills: marketing, SEO, communication, Excel, PowerPoint, social media, customer service.
Experience:
- Marketing Coordinator, 2021-2024: ran email campaigns, managed social media,
  analysed engagement with Excel.
Education: B.A. Communications.
""".strip(),
    "borderline_match.txt": """
Alex Lee — Data Analyst
Summary: Data analyst with 4 years of experience. Comfortable with Python and SQL.
Skills: Python, SQL, pandas, data analysis, statistics, Tableau, machine learning.
Experience:
- Data Analyst, 2020-2024: built dashboards in Tableau, wrote SQL queries,
  prototyped a churn model with scikit-learn.
Education: B.Sc. Statistics.
""".strip(),
}

__all__ = ["SAMPLE_JD", "SAMPLE_RESUMES"]
