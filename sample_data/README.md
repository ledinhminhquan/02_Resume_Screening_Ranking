# `sample_data/` — committed synthetic samples

These small, **fully synthetic** files (no real personal data) are safe to commit
and let you try the system without downloading any dataset:

```bash
# Rank the two sample resumes against the sample JD
resume-screener match --resumes sample_data --jd sample_data/job_description.txt

# Screen one resume against the JD (full agentic pipeline)
resume-screener screen --resume sample_data/resume_strong.txt --jd sample_data/job_description.txt
```

`resume_strong.txt` is an ML engineer (should SHORTLIST against the ML JD);
`resume_weak.txt` is a marketing profile (should REVIEW/REJECT).
