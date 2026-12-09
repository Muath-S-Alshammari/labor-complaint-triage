---
title: Arabic Labor Complaint Triage
short_description: Arabic labor complaint category and urgency
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12.12"
app_file: app.py
license: mit
models:
  - Muath-S-Alshammari/labor-complaint-triage-arabert-category
  - Muath-S-Alshammari/labor-complaint-triage-arabert-urgency
---

# Arabic Labor Complaint Triage

Research prototype on synthetic data. Not an official HRSD system.

Paste an Arabic labor complaint to get its category (5 labels) and urgency (3 labels) from two
fine-tuned AraBERT models. A prediction is marked for human review when its confidence is below
the threshold chosen on validation data, or when the complaint mentions a safety indicator
(harassment, assault, threat, injury, fire or gas, self-harm). The safety rule never changes a
model label.

The app uses the text only to compute the prediction; it does not store or log it.

The models run on CPU, not on the ZeroGPU GPU. GPU calls count against each visitor's daily
ZeroGPU quota, which runs out after a few classifications without a login. On CPU there is no
quota, so you can try it without an account.

- Source and evaluation: https://github.com/Muath-S-Alshammari/labor-complaint-triage
- Category model: https://huggingface.co/Muath-S-Alshammari/labor-complaint-triage-arabert-category
- Urgency model: https://huggingface.co/Muath-S-Alshammari/labor-complaint-triage-arabert-urgency

The models were trained and tested on synthetic complaints only; expect lower accuracy on real text.
