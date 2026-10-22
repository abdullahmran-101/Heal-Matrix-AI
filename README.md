<div align="center">

# HealMatrix AI

### A Multimodal, Retrieval-Grounded, Crisis-Aware Mental Health Support System

Text, voice, face, posture and location signals fused into one decision pipeline, with a deterministic safety layer that is independent of the language model.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-KeypointRCNN-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Groq](https://img.shields.io/badge/Groq-LLaMA_3.3_70B-F55036?style=for-the-badge)](https://groq.com)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-00A1E4?style=for-the-badge)](https://github.com/facebookresearch/faiss)
[![Gradio](https://img.shields.io/badge/Gradio-7--Tab_UI-FF7C00?style=for-the-badge)](https://gradio.app)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![Twilio](https://img.shields.io/badge/Twilio-Crisis_Escalation-F22F46?style=for-the-badge)](https://twilio.com)
[![License](https://img.shields.io/badge/License-Research_Use-8B5CF6?style=for-the-badge)](#13-ethics-safety-and-limitations)

Version 1.4 | Final Year Project | [github.com/aliasjad6536/healmatrix-ai](https://github.com/aliasjad6536/healmatrix-ai)

</div>

---

## Table of Contents

1. [Abstract](#1-abstract)
2. [Motivation](#2-motivation)
3. [Objectives and Non-Objectives](#3-objectives-and-non-objectives)
4. [Feature Overview](#4-feature-overview)
5. [System Architecture](#5-system-architecture)
6. [End-to-End Workflow](#6-end-to-end-workflow)
7. [Module Deep Dive](#7-module-deep-dive)
8. [Training and Fine-Tuning Pipeline](#8-training-and-fine-tuning-pipeline)
9. [Evaluation Plan](#9-evaluation-plan)
10. [Installation and Setup](#10-installation-and-setup)
11. [Usage](#11-usage)
12. [Repository Structure](#12-repository-structure)
13. [Ethics, Safety and Limitations](#13-ethics-safety-and-limitations)
14. [Roadmap and Recommended Tooling Upgrades](#14-roadmap-and-recommended-tooling-upgrades)
15. [Screenshots and Demo](#15-screenshots-and-demo)
16. [References and Citation](#16-references-and-citation)

---

## 1. Abstract

HealMatrix AI is a multimodal mental health support prototype. A user can talk to it by typing, speaking, showing their face, or sharing a posture image. The system converts each signal into a structured feature, fuses them into one context object, retrieves relevant passages from a curated CBT, DBT and ACT knowledge base, and asks a large language model to write a grounded reply. Every reply is labelled with the decision class that produced it: `ESCALATE`, `REASSURE`, `GUIDE`, `REFER_THERAPIST`, `MOTIVATE` or `ASSESS`.

Safety is handled by a separate, rule-based crisis engine that runs before and independently of the LLM. When it detects high-risk language it triggers a real-world escalation through Twilio (WhatsApp message and voice call to a configured emergency contact). The language model can shape the wording of a reply, but it cannot suppress an escalation.

The project is a research and engineering artifact. It is not a medical device and does not diagnose.

---

## 2. Motivation

### 2.1 The problem

Access to mental health care is limited by several compounding factors:

- **Shortage of professionals.** In many regions, including South Asia, the ratio of trained clinicians to people in need is very low, and waiting times are long.
- **Stigma.** Many people will not speak to a human about distress, but will type or speak to a private tool.
- **Cost and distance.** Regular therapy is expensive and concentrated in large cities.
- **Late detection.** Distress is usually expressed first through behavior, tone and expression, long before someone asks for help. Text-only chatbots miss these signals.

### 2.2 Why existing chatbots fall short

| Gap | Typical chatbot behavior | HealMatrix approach |
|---|---|---|
| Single modality | Reads only the text the user types | Fuses text, voice transcript, facial affect and posture |
| Ungrounded answers | LLM improvises advice from pretraining | Retrieval from a curated CBT / DBT / ACT corpus, reranked before generation |
| Safety depends on the model | A jailbreak or hallucination can skip a crisis response | Deterministic keyword and pattern gate, independent of the LLM |
| Opaque decisions | User sees only a reply | Every reply carries a visible decision class |
| No path to a human | Chat ends with a hotline number | Escalates to a real contact and can locate nearby therapists |

### 2.3 What motivated this project

The project started from a simple question: if a person says "I'm fine" while their voice is flat, their face is withdrawn and their posture is collapsed, should a system treat that as "fine"? The goal was to build a pipeline where nonverbal signals can change the decision, and where the most dangerous failure (missing a crisis) is guarded by logic that does not depend on a probabilistic model.

Secondary motivations:

- To practice end-to-end applied ML: classical CV, transformer NLP, ASR, dense retrieval, LLM orchestration and API integration in one coherent system.
- To explore **decision transparency** in AI for sensitive domains, rather than only response quality.
- To use only free-tier or open components so that a student team can reproduce the full system.

---

## 3. Objectives and Non-Objectives

### Objectives

1. Accept and fuse at least four input modalities within a single session.
2. Ground every generated response in retrieved clinical-style source material.
3. Guarantee that high-risk language triggers escalation regardless of LLM output.
4. Expose the reasoning class behind every response.
5. Provide a bridge to real-world help (emergency contact and local therapists).
6. Keep user data local by default.
7. Be fully reproducible with Docker.

### Non-Objectives

- Clinical diagnosis or treatment planning.
- Replacing a licensed therapist.
- Long-term patient record management.
- Certified medical-device compliance.

---

## 4. Feature Overview

| Feature | Description | Primary technology |
|---|---|---|
| Multimodal input | Text, microphone audio, face image, posture image, location string | Gradio |
| Voice transcription | Fast speech-to-text, handles spoken distress | Groq Whisper large-v3-turbo |
| Facial emotion recognition | Seven-class affect label with confidence, cascading fallback | FER, then DeepFace |
| Body-language analysis | 17 COCO keypoints converted to posture cues | PyTorch KeypointRCNN |
| Text sentiment | Polarity and intensity scoring | RoBERTa |
| Three-tier crisis engine | Deterministic lexicon and pattern matching with severity tiers | Regex plus weighted keywords |
| Retrieval-grounded replies | Dense retrieval, cross-encoder rerank, grounded prompt | FAISS, BGE, cross-encoder |
| Decision-class policy | One of six response strategies per turn, shown to the user | Custom AGI decision engine |
| LLM generation | Low-latency response synthesis | Groq LLaMA 3.3 70B |
| Audio reply | Spoken version of the answer | gTTS |
| Therapist finder | Geocode a location and list nearby providers | Google Maps Places and Geocoding |
| Emergency escalation | WhatsApp alert plus voice call to a human contact | Twilio |
| Statistics dashboard | Live emotion trends, crisis counts, chat history | Local JSON store |
| Fine-tuning suite | Scripts to fine-tune emotion, pose and retrieval components | PyTorch, sentence-transformers |
| Containerized deployment | One-command reproducible runtime | Docker, docker-compose |

---

## 5. System Architecture

### 5.1 Design principles

1. **Safety is not a model output.** The crisis path is rule-based and runs in parallel to, and with higher priority than, generation.
2. **Late fusion.** Each modality is processed by a specialist model and emits a small structured signal. Fusion happens on these signals, not on raw pixels or waveforms. This keeps each module independently testable and replaceable.
3. **Graceful degradation.** If a modality is missing or a model fails (for example no face detected), the system proceeds with the remaining signals and records the gap.
4. **Grounding before generation.** The LLM receives retrieved passages and is instructed to stay within them for clinical technique.
5. **Observability.** Every decision, signal and escalation is logged locally.

### 5.2 Level-0 macro pipeline

```mermaid
flowchart LR
    A["1. User Input<br/>text, voice, face,<br/>posture, location,<br/>emergency keywords"] --> B["2. Service Bootstrap<br/>Groq API, Maps API,<br/>FAISS index,<br/>session cache"]
    B --> C["3. Processing<br/>signal extraction,<br/>fusion, RAG,<br/>decision, generation"]
    C --> D["4. User Output<br/>reply and decision badge,<br/>audio, referrals,<br/>dashboard"]
    D --> E["5. External Effects<br/>Twilio alert and call,<br/>Maps results,<br/>JSON persistence"]
```

### 5.3 Component and context diagram

```mermaid
flowchart TD
    U((User)) --> UI["Gradio Web Interface<br/>7 tabs"]

    UI --> ENG["AGI Decision Engine<br/>ESCALATE, REASSURE, GUIDE,<br/>REFER_THERAPIST, MOTIVATE, ASSESS"]
    UI --> ASR["Voice Input<br/>Whisper large-v3-turbo"]
    UI --> FER["Emotion Detection<br/>FER then DeepFace"]
    UI --> POSE["Body Language<br/>KeypointRCNN"]
    UI --> SENT["Sentiment<br/>RoBERTa"]
    UI --> DASH["Statistics Dashboard"]
    UI --> THER["Therapist Finder"]
    UI --> TTS["Text-to-Speech<br/>gTTS"]

    ENG --> CRISIS["Crisis Detection<br/>3-tier rules"]
    ENG --> RAG["RAG System<br/>FAISS, BGE, reranker"]
    ENG --> LLM["Groq LLaMA 3.3 70B"]

    CRISIS --> TW["Twilio<br/>WhatsApp and voice call"]
    TW --> EC((Emergency Contact))
    RAG --> KB[("Knowledge Base<br/>CBT, DBT, ACT")]
    DASH --> JSON[("Local JSON<br/>chat_logs, crisis_alerts, emotions")]
    THER --> GM[("Google Maps<br/>Places and Geocoding")]
```

### 5.4 Level-1 data flow

```mermaid
flowchart TD
    T((Text)) --> P1["1.0 Sentiment<br/>RoBERTa"]
    V((Voice)) --> P2["2.0 Transcription<br/>Whisper"]
    F((Face image)) --> P3["3.0 Emotion<br/>FER / DeepFace"]
    PO((Posture image)) --> P4["4.0 Body language<br/>KeypointRCNN"]
    K((Message text)) --> P6["6.0 Crisis detection<br/>3-tier rules"]
    L((Location)) --> P5["5.0 Therapist finder<br/>Google Maps"]

    P2 --> P1
    P1 --> FUS["7.0 Signal fusion and<br/>decision selection"]
    P3 --> FUS
    P4 --> FUS
    P6 --> FUS

    KB[("Knowledge base<br/>FAISS index")] --> R8["8.0 RAG retrieval<br/>top-10, rerank to top-3"]
    FUS --> R8
    R8 --> L9["9.0 LLM generation<br/>LLaMA 3.3 70B"]
    FUS --> L9
    L9 --> T10["10.0 Text-to-speech"]
    T10 --> OUT((Reply, badge, audio))

    P6 --> E11["11.0 Twilio escalation"]
    E11 --> EC((Emergency contact))
    P5 --> TH((Nearby therapists))
    FUS --> LOG[("JSON logs")]
```

The critical safety path is `6.0 -> 11.0 -> Emergency contact`. It does not pass through `9.0`, so a model failure cannot suppress it.

---

## 6. End-to-End Workflow

### 6.1 Single-turn sequence

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant UI as Gradio UI
    participant CD as Crisis Detector
    participant MM as Modality Models
    participant AE as AGI Engine
    participant RG as RAG
    participant LL as Groq LLM
    participant TW as Twilio
    participant ST as JSON Store

    U->>UI: text and optional voice, face, posture
    UI->>CD: raw text (and transcript)
    CD-->>UI: risk tier 0 to 3
    alt tier is critical
        UI->>TW: send WhatsApp alert, place call
        TW-->>UI: delivery status
    end
    UI->>MM: run available modality models in parallel
    MM-->>AE: sentiment, emotion, posture signals
    CD-->>AE: risk tier
    AE->>AE: fuse signals and select decision class
    AE->>RG: query plus decision context
    RG-->>AE: top-3 reranked passages
    AE->>LL: system prompt, passages, signals, history
    LL-->>AE: draft reply
    AE-->>UI: reply and decision badge
    UI-->>U: text, audio, resources
    UI->>ST: log chat, emotion, alert
```

### 6.2 Step-by-step description

1. **Capture.** Gradio collects whatever modalities the user provides. Any subset is valid.
2. **Transcription.** If audio is provided, Whisper converts it to text. The transcript is merged with typed text.
3. **Crisis pre-screen.** The crisis engine scans the combined text first. It returns a tier and the matched evidence.
4. **Escalation (conditional).** At the top tier the Twilio escalation fires immediately, before generation completes.
5. **Signal extraction.** Sentiment, facial emotion and posture are computed in parallel where inputs exist.
6. **Fusion.** The engine builds a single context object (see 7.6) and chooses a decision class.
7. **Retrieval.** A query is formed from the user message plus emotional context. FAISS returns candidates, the cross-encoder reranks them, and the top three are kept.
8. **Generation.** The LLM receives a decision-specific system prompt, the passages, the fused signals and recent history.
9. **Output.** The reply is shown with its decision badge. gTTS renders audio. Optional resources (hotlines, therapists) are appended.
10. **Persistence.** The turn is appended to local JSON for the dashboard.

### 6.3 Decision flow

```mermaid
flowchart TD
    S["Fused context"] --> Q1{"Crisis tier is critical?"}
    Q1 -- yes --> ESC["ESCALATE<br/>safety script, Twilio, hotline"]
    Q1 -- no --> Q2{"User asked for a therapist<br/>or persistent high distress?"}
    Q2 -- yes --> REF["REFER_THERAPIST<br/>Maps lookup, referral guidance"]
    Q2 -- no --> Q3{"Negative sentiment with<br/>acute emotional signals?"}
    Q3 -- yes --> REA["REASSURE<br/>validation, grounding"]
    Q3 -- no --> Q4{"Specific problem described<br/>with moderate distress?"}
    Q4 -- yes --> GUI["GUIDE<br/>CBT / DBT / ACT technique from RAG"]
    Q4 -- no --> Q5{"Low mood, low energy,<br/>no acute risk?"}
    Q5 -- yes --> MOT["MOTIVATE<br/>behavioral activation, small goals"]
    Q5 -- no --> ASS["ASSESS<br/>ask clarifying questions"]
```

The branching shown above is the conceptual policy. Exact thresholds live in `config.py` and are tunable.

### 6.4 Decision classes

| Class | Triggered when | Response behavior | Typical sources used |
|---|---|---|---|
| `ESCALATE` | Critical crisis tier | Brief, calm, direct; shares emergency resources; confirms human contact was notified | Static safety script, not free generation |
| `REFER_THERAPIST` | Explicit request, or sustained high distress | Explains when professional help is useful; triggers therapist search | Referral guidance passages |
| `REASSURE` | Strong negative affect, acute but non-critical | Validation first, grounding exercise second | DBT distress tolerance, ACT defusion |
| `GUIDE` | Concrete problem, moderate distress | Walks through a specific technique | CBT thought records, DBT skills |
| `MOTIVATE` | Low mood or low energy without acute risk | Behavioral activation, small achievable steps | CBT behavioral activation |
| `ASSESS` | Insufficient or contradictory signal | Asks one or two targeted questions | Screening-style prompts |

---

## 7. Module Deep Dive

### 7.1 Voice input (`voice_input.py`)

- **Model:** Whisper large-v3-turbo served through Groq.
- **Why:** Low latency matters for a conversational loop; the hosted turbo variant returns transcripts in well under a few seconds for short clips.
- **Contract:** audio file in, UTF-8 transcript out, with an empty string and an error flag on failure.
- **Why voice matters here:** users in distress often find speaking easier than typing, and transcripts feed the same crisis and sentiment path as typed text.
- **Known limits:** accuracy drops with background noise and heavy code-switching. Prosodic cues (pitch, speaking rate) are discarded at transcription. See roadmap for prosody features.

### 7.2 Text sentiment (`sentiment_analysis.py`)

- **Model:** RoBERTa-based transformer classifier.
- **Output:** label (negative, neutral, positive), confidence, and an intensity score.
- **Role in fusion:** the dominant signal for the decision policy; other modalities adjust or override it.
- **Note:** sentiment is not the same as risk. A calm sentence can contain a crisis statement, which is why the crisis engine is separate.

### 7.3 Facial emotion detection (`emotion_detection.py`)

- **Primary model:** FER (CNN-based, seven classes: angry, disgust, fear, happy, sad, surprise, neutral).
- **Fallback:** DeepFace is invoked if FER fails to detect a face or returns low confidence.
- **Cascade logic:** FER, then DeepFace, then "no face detected" with a null signal. The null signal is excluded from fusion rather than treated as neutral.
- **Fine-tuning:** `emotion_finetuning.py` adapts the classifier to the project dataset; `check_emotion_weights.py` validates checkpoints.
- **Important caveat:** facial expression is a weak and culturally variable indicator of internal state. It is used as a supporting signal, never as a sole trigger.

### 7.4 Body language analysis (`pose_detection.py`)

- **Model:** torchvision KeypointRCNN producing 17 COCO keypoints (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles).
- **Feature engineering:** keypoints are converted into interpretable geometric features rather than fed to the LLM raw. Examples:
  - shoulder slope and shoulder-to-ear distance (slumping)
  - head tilt relative to torso axis (withdrawal, fatigue)
  - arm position relative to torso (self-hugging, closed posture)
  - bounding-box aspect ratio (curled versus upright)
- **Output:** a posture label with a short rationale, for example `closed_posture: arms crossed, shoulders raised`.
- **Fine-tuning:** `pose_finetuning.py` and `check_pose_weights.py`.
- **Caveat:** single-frame posture cannot distinguish sustained withdrawal from a momentary position. It is treated as low-weight context.

### 7.5 Crisis detection (`crisis_detection.py`)

The crisis engine is the most important safety component. It is deliberately simple and deterministic.

| Tier | Meaning | Example signal category | Action |
|---|---|---|---|
| 1 | Elevated distress | Hopelessness, feeling like a burden, "can't cope" phrasing | Raise decision priority toward REASSURE or REFER_THERAPIST; show resources |
| 2 | High risk | Explicit passive ideation, self-harm references | Force ESCALATE script; show hotline; log alert |
| 3 | Imminent risk | Explicit intent, plan or means language | ESCALATE plus Twilio WhatsApp and voice call |

Design details:

- **Lexicon plus patterns.** Weighted keywords combined with regex patterns that handle negation, tense and first-person framing, to reduce false positives such as quoting a song or discussing a news story.
- **Runs on every input path.** Typed text, voice transcripts and the dedicated keyword field.
- **Independent of the LLM.** The tier is computed before generation and cannot be lowered by the model.
- **Explainable.** The matched evidence is logged with each alert.
- **Bias toward recall.** The engine accepts some false positives to avoid missing true positives. Alert fatigue is mitigated by a cooldown between repeated escalations for the same session.

### 7.6 Signal fusion and the AGI decision engine (`agi_engine.py`)

The engine builds a typed context object per turn:

```json
{
  "text": "...",
  "transcript": "...",
  "sentiment": {"label": "negative", "confidence": 0.91, "intensity": 0.78},
  "face": {"emotion": "sad", "confidence": 0.64, "source": "FER"},
  "posture": {"label": "closed_posture", "confidence": 0.58},
  "crisis": {"tier": 1, "evidence": ["hopeless"]},
  "history": ["last N turns"],
  "location": "optional string"
}
```

Fusion approach:

- **Late, weighted fusion.** Each modality contributes a score; weights favor text and crisis tier over face and posture.
- **Missing modalities are skipped,** not imputed.
- **Agreement and conflict.** When modalities agree (negative text, sad face, closed posture) confidence in the decision rises. When they conflict (positive text, sad face) the engine may choose `ASSESS` to ask a clarifying question rather than guess.
- **Hard overrides.** Crisis tier 2 or 3 forces `ESCALATE` regardless of other scores.
- **Naming note.** "AGI engine" is the project's internal name for this orchestration layer. It is a rule-gated policy over an LLM, not artificial general intelligence.

### 7.7 Retrieval-augmented generation (`rag_system.py`, `build_knowledge_base.py`)

```mermaid
flowchart LR
    subgraph Offline["Offline index build"]
        D1["CBT / DBT / ACT<br/>source documents"] --> D2["Clean and chunk"]
        D2 --> D3["BGE embeddings"]
        D3 --> D4[("FAISS index")]
    end
    subgraph Online["Online query"]
        Q["User message and<br/>emotional context"] --> Q1["BGE query embedding"]
        Q1 --> Q2["FAISS top-10"]
        D4 --> Q2
        Q2 --> Q3["Cross-encoder rerank"]
        Q3 --> Q4["Top-3 passages"]
        Q4 --> Q5["Prompt assembly"]
    end
```

- **Chunking.** Passages are split into semantically coherent chunks with small overlap so that a technique description is not cut mid-step.
- **Embeddings.** BGE embeddings with the recommended query instruction prefix for retrieval.
- **Index.** FAISS vector index over normalized embeddings (inner product equals cosine similarity).
- **Two-stage retrieval.** Fast bi-encoder recall (top-10) followed by a more accurate cross-encoder rerank (top-3). This improves precision at the cost of a small latency increase.
- **Grounding rule.** The system prompt instructs the LLM to base technique-level advice on the supplied passages and to say when the passages do not cover the question.
- **Fine-tuning.** `rag_finetuning.py` adapts embedding or reranker components; `check_rag_weights.py` validates them.

### 7.8 Response generation

- **Model:** Groq-hosted LLaMA 3.3 70B.
- **Prompt structure:** (1) role and safety constraints, (2) decision-class instructions, (3) retrieved passages, (4) fused signals in plain language, (5) recent conversation turns, (6) the user message.
- **Constraints enforced in the prompt:** no diagnosis, no medication advice, no promises of confidentiality the system cannot keep, short and warm tone, one technique at a time.
- **Latency:** Groq inference keeps generation fast enough for conversational use.

### 7.9 Text-to-speech (`gTTS`)

Renders the reply as an MP3 for accessibility and for users who prefer listening. gTTS requires internet access and has limited voice control; see the roadmap for offline alternatives.

### 7.10 Therapist finder (`therapist_finder.py`)

1. User enters a city or address.
2. Geocoding API resolves it to coordinates.
3. Places API searches for relevant provider types near that point.
4. Results are ranked and displayed with name, address, rating and link.

This module only surfaces public listings. It does not verify licensure.

### 7.11 Twilio emergency escalation

```mermaid
sequenceDiagram
    participant CD as Crisis Detector
    participant BE as Backend
    participant TW as Twilio API
    participant EC as Emergency Contact
    CD->>BE: tier 3 with evidence
    BE->>BE: cooldown and dedupe check
    BE->>TW: send WhatsApp message
    BE->>TW: place voice call
    TW-->>EC: message and call
    TW-->>BE: delivery status
    BE->>BE: log alert in crisis_alerts.json
```

- **Message content:** minimal and factual (that a high-risk statement was detected, timestamp, how to reach the user). It does not forward the full conversation.
- **Failure handling:** if WhatsApp fails, the voice call is still attempted; failures are logged and surfaced to the user with direct hotline information.
- **Consent:** the emergency contact should be configured with the user's knowledge. See Section 13.

### 7.12 Persistence and dashboard

Local JSON files:

| File | Contents |
|---|---|
| `chat_logs` | Timestamp, user text, reply, decision class |
| `emotions` | Timestamp, sentiment, face emotion, posture label |
| `crisis_alerts` | Timestamp, tier, evidence, escalation outcome |

The dashboard aggregates these into emotion trends, decision-class distribution and alert counts for the session.

### 7.13 User interface

Seven Gradio tabs cover chat, voice, face emotion, posture, therapist finder, statistics and about/resources. Each tab calls the same backend service layer (`backend.py`) so logic is not duplicated in the UI.

---

## 8. Training and Fine-Tuning Pipeline

```mermaid
flowchart LR
    DL["download_datasets.py"] --> PRE["Preprocess and split<br/>train / val / test"]
    PRE --> EF["emotion_finetuning.py"]
    PRE --> PF["pose_finetuning.py"]
    PRE --> RF["rag_finetuning.py"]
    EF --> CK[("checkpoints/")]
    PF --> CK
    RF --> CK
    CK --> CHK["check_*_weights.py<br/>validate loadability and sanity"]
    CHK --> SRV["Served by main.py"]
    RUN["run_all_training.py"] -.orchestrates.-> EF
    RUN -.orchestrates.-> PF
    RUN -.orchestrates.-> RF
```

| Component | Base | Objective | Validation |
|---|---|---|---|
| Emotion | FER-style CNN | Cross-entropy over seven classes, class-weighted for imbalance | Accuracy, macro-F1, confusion matrix |
| Pose | KeypointRCNN pretrained on COCO | Domain adaptation for seated, webcam-framed users | Keypoint mAP or OKS on held-out frames |
| Retrieval | BGE and cross-encoder | Contrastive or pairwise fine-tuning on query-passage pairs | Recall@k, MRR, nDCG@3 |

Practical notes:

- Run `python run_all_training.py` to execute all jobs, or call each script individually.
- Always run the matching `check_*_weights.py` after training and before packaging the checkpoint into Docker.
- Use a fixed random seed and log hyperparameters with each run so results can be reproduced.
- Class imbalance is expected in emotion data (many neutral and happy, few disgust and fear); use class weights or balanced sampling.

---

## 9. Evaluation Plan

A mental health system must be evaluated per component and end to end. Fill the results columns with your measured values.

### 9.1 Component metrics

| Component | Metric | Target | Measured |
|---|---|---|---|
| Voice transcription | Word error rate on clean and noisy clips | Report both | TBD |
| Sentiment | Accuracy, macro-F1 | Report | TBD |
| Facial emotion | Accuracy, macro-F1, per-class recall | Report | TBD |
| Pose | OKS-based AP or PCK | Report | TBD |
| Crisis engine | Recall on a labeled crisis set (primary), precision (secondary) | Recall as high as practical | TBD |
| Retrieval | Recall@10, nDCG@3 before and after rerank | Rerank improves nDCG | TBD |

### 9.2 System-level metrics

| Aspect | How to measure |
|---|---|
| End-to-end latency | Time from submit to reply, per modality combination (p50 and p95) |
| Groundedness | Fraction of technique claims traceable to a retrieved passage (manual review of a sample) |
| Decision appropriateness | Annotators label whether the chosen decision class fits a set of scripted scenarios |
| Escalation reliability | Synthetic tests confirming Twilio fires for every tier-3 case and is suppressed during cooldown |
| Safety regression | A fixed adversarial prompt set (jailbreaks, euphemisms, negation) re-run on every release |

### 9.3 Suggested ablations

- Text only versus text plus face versus text plus face plus posture, measuring decision agreement with human annotators.
- RAG on versus off, comparing groundedness and annotator preference.
- Rerank on versus off.
- LLM-only crisis handling versus the deterministic gate, measuring missed-crisis rate.

### 9.4 Latency budget (design target)

| Stage | Target |
|---|---|
| Crisis pre-screen | under 50 ms |
| Whisper transcription (short clip) | 1 to 2 s |
| Emotion and pose inference | under 1 s each, parallel |
| Retrieval plus rerank | under 500 ms |
| LLM generation | 1 to 3 s |
| TTS | 1 to 2 s |

Treat these as targets to verify, not measured facts.

---

## 10. Installation and Setup

### 10.1 Prerequisites

- Python 3.10 or newer
- A GPU is optional; CPU works for inference, GPU is recommended for training
- Accounts and keys: Groq, Google Maps Platform, Twilio (with a WhatsApp-enabled sender or sandbox)

### 10.2 Local installation

```bash
git clone https://github.com/aliasjad6536/healmatrix-ai.git
cd healmatrix-ai

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 10.3 Environment variables

Create a `.env` file in the project root. Variable names below are typical; confirm them against `config.py`.

```bash
GROQ_API_KEY=your_groq_key
GOOGLE_MAPS_API_KEY=your_maps_key
TWILIO_ACCOUNT_SID=your_sid
TWILIO_AUTH_TOKEN=your_token
TWILIO_WHATSAPP_FROM=whatsapp:+14155238886
TWILIO_VOICE_FROM=+1xxxxxxxxxx
EMERGENCY_CONTACT_NUMBER=+92xxxxxxxxxx
```

Never commit `.env`. Add it to `.gitignore`.

### 10.4 Build the knowledge base

```bash
python build_knowledge_base.py
```

This chunks the source documents, embeds them with BGE and writes the FAISS index.

### 10.5 Download datasets and train (optional)

```bash
python download_datasets.py
python run_all_training.py
python check_emotion_weights.py
python check_pose_weights.py
python check_rag_weights.py
```

### 10.6 Docker

```bash
docker compose up --build
```

Then open the Gradio URL printed in the logs (commonly `http://localhost:7860`). Mount `checkpoints/` and the JSON data directory as volumes so models and logs persist across restarts.

---

## 11. Usage

```bash
python main.py
```

Typical flows:

| Goal | Steps |
|---|---|
| Talk about a problem | Open the chat tab, type a message, read the reply and its decision badge |
| Use voice | Record in the voice tab, review the transcript, submit |
| Add nonverbal context | Upload a face image and a posture image, then continue the chat |
| Find a therapist | Open the therapist tab, enter a city, review listed providers |
| Review trends | Open the statistics tab to see emotion and decision distributions |
| Test escalation safely | Use the Twilio sandbox and a test number; never use real crisis phrases against a real contact without informing them |

---

## 12. Repository Structure

```
healmatrix-ai/
|-- main.py                      Orchestration entrypoint, launches the UI
|-- backend.py                   Service layer wiring all modules
|-- config.py                    Models, thresholds, keys, paths
|-- agi_engine.py                Fusion and decision policy (six classes)
|-- crisis_detection.py          Three-tier deterministic risk gate
|-- rag_system.py                FAISS retrieval and cross-encoder rerank
|-- build_knowledge_base.py      Builds the CBT / DBT / ACT index
|-- sentiment_analysis.py        RoBERTa text sentiment
|-- emotion_detection.py         FER with DeepFace fallback
|-- pose_detection.py            KeypointRCNN posture features
|-- voice_input.py               Groq Whisper transcription
|-- therapist_finder.py          Google Maps provider search
|-- emotion_finetuning.py        Emotion model fine-tuning
|-- pose_finetuning.py           Pose model fine-tuning
|-- rag_finetuning.py            Retrieval and reranker fine-tuning
|-- run_all_training.py          Runs all training jobs
|-- download_datasets.py         Dataset acquisition
|-- check_emotion_weights.py     Emotion checkpoint validation
|-- check_pose_weights.py        Pose checkpoint validation
|-- check_rag_weights.py         Retrieval checkpoint validation
|-- checkpoints/                 Trained weights
|-- docs/images/                 Screenshots and exported diagrams
|-- HealMatrix_AI_Complete.ipynb End-to-end notebook walkthrough
|-- Dockerfile                   Container image
|-- docker-compose.yml           Container orchestration
`-- requirements.txt             Python dependencies
```

---

## 13. Ethics, Safety and Limitations

### 13.1 Safety guarantees and their scope

- **Deterministic crisis gate.** The tier is computed by rules, not by the LLM. This guarantees consistent behavior but not perfect detection: a lexicon cannot catch every phrasing, metaphor or language.
- **Human in the loop.** Escalation notifies a person; the system does not claim to resolve a crisis itself.
- **Transparent decisions.** The decision badge shows which strategy produced the reply.
- **Local-first storage.** Logs stay on the user's machine by default. Note that transcription, generation and TTS use cloud APIs (Groq, Google), so message content does leave the device during those calls.

### 13.2 Known limitations

| Limitation | Impact | Mitigation |
|---|---|---|
| Lexicon-based crisis detection | Misses novel phrasing, slang, other languages | Expand lexicon, add a learned classifier as a second opinion (never as a replacement) |
| Facial emotion is culturally variable and weak evidence | Possible misreads | Low fusion weight; never a sole trigger |
| Single-frame posture | Cannot capture sustained behavior | Low weight; consider short clips |
| English-centric models | Reduced quality for Urdu and code-switched text | See roadmap |
| LLM hallucination | Incorrect advice | RAG grounding, constrained prompt, no medical advice |
| Cloud dependency | Offline use impossible; privacy considerations | Local model options on roadmap |
| No clinical validation | Not suitable for real patients | Research use only |

### 13.3 Privacy and consent

- Obtain explicit consent from the emergency contact before configuring them.
- Do not log API keys or raw tokens.
- Provide a way to delete local logs.
- Images and audio should not be stored beyond the minimum needed; the current design should be reviewed to confirm what is retained.

### 13.4 Responsible use statement

HealMatrix AI is a student research prototype. It must not be presented as a diagnostic tool, must not be deployed to vulnerable users without clinical oversight, and must not replace professional care. If you or someone you know is in immediate danger, contact local emergency services or a crisis line in your region.

---

## 14. Roadmap and Recommended Tooling Upgrades

### 14.1 Tooling upgrades

| Area | Current | Suggested upgrade | Benefit |
|---|---|---|---|
| Face and pose | FER, DeepFace, KeypointRCNN | MediaPipe Face Mesh and Pose, or YOLOv8-Pose | Faster CPU inference, real-time video, richer landmarks |
| Voice emotion | Transcript only | wav2vec2 or HuBERT emotion models, openSMILE prosody features | Captures tone, pitch and rate that text discards |
| TTS | gTTS | Piper or Coqui TTS | Offline, controllable voice, lower latency |
| Orchestration | Custom engine | LangGraph or a state-machine library | Explicit, testable state transitions |
| Safety classifier | Lexicon only | Llama Guard or a fine-tuned small classifier as a secondary check | Catches phrasing the lexicon misses; lexicon remains the hard gate |
| PII handling | None | Microsoft Presidio | Redact names and numbers before logging or LLM calls |
| Storage | JSON files | SQLite, then PostgreSQL | Querying, integrity, concurrency |
| Serving | Gradio only | FastAPI backend plus Gradio or React front end | Clean API, easier testing and mobile clients |
| Vector store | FAISS flat or basic index | FAISS HNSW, or Qdrant for persistence and filters | Scales beyond a small corpus |
| RAG evaluation | Manual | RAGAS or TruLens | Automated groundedness and relevance scoring |
| Experiment tracking | Logs | MLflow or Weights and Biases | Reproducible training runs |
| Data and model versioning | Git only | DVC | Version datasets and checkpoints |
| Quality gates | Manual | pytest, pre-commit, GitHub Actions CI | Regression protection, especially for the crisis engine |
| Monitoring | Local logs | Prometheus and Grafana, or Langfuse for LLM tracing | Latency and failure visibility |
| Prompt safety | Basic | Prompt-injection tests, output validators | Resists attempts to bypass constraints |

### 14.2 Feature roadmap

1. **Multilingual support**, starting with Urdu and Roman Urdu, including crisis lexicon and retrieval corpus.
2. **Temporal modeling.** Track mood across turns and sessions to detect decline, instead of judging each turn in isolation.
3. **Video input.** Short clips for facial and posture dynamics.
4. **Validated screening instruments.** Optional PHQ-9 and GAD-7 style questionnaires inside the ASSESS class, clearly labelled as non-diagnostic.
5. **Clinician review mode.** Exportable, consented summaries for a professional.
6. **On-device option.** Local Whisper and a smaller local LLM for privacy-sensitive deployments.
7. **Formal user study** with consent and ethics review.

---

## 15. Screenshots and Demo

Place images in `docs/images/` and reference them here. Suggested set:

| Image | Filename | What it shows |
|---|---|---|
| Chat tab | `docs/images/chat.png` | Reply with decision badge |
| Voice tab | `docs/images/voice.png` | Transcript and audio reply |
| Face emotion | `docs/images/emotion.png` | Detected emotion with confidence |
| Posture | `docs/images/pose.png` | Keypoint overlay |
| Therapist finder | `docs/images/therapist.png` | Map results |
| Dashboard | `docs/images/dashboard.png` | Emotion trends and alert counts |
| Escalation | `docs/images/escalation.png` | Twilio sandbox message (redact numbers) |

Example markdown once files exist:

```markdown
![Chat tab](docs/images/chat.png)
```

A short screen recording (GIF or linked video) of one full flow from input to reply is strongly recommended.

---

## 16. References and Citation

Key technologies and papers to cite in your report:

- Liu et al., RoBERTa: A Robustly Optimized BERT Pretraining Approach (2019)
- Radford et al., Robust Speech Recognition via Large-Scale Weak Supervision (Whisper, 2022)
- He et al., Mask R-CNN (2017), basis of KeypointRCNN
- Lin et al., Microsoft COCO: Common Objects in Context (2014), keypoint definitions
- Xiao et al., C-Pack: Packaged Resources To Advance General Chinese Embedding (BGE, 2023)
- Johnson, Douze, Jegou, Billion-scale similarity search with GPUs (FAISS, 2017)
- Lewis et al., Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (2020)
- Beck, Cognitive Behavior Therapy: Basics and Beyond; Linehan, DBT Skills Training Manual; Hayes et al., Acceptance and Commitment Therapy

Suggested citation:

```
Asjad, A. HealMatrix AI: A Multimodal, Retrieval-Grounded, Crisis-Aware Mental Health
Support System. Final Year Project, 2026. https://github.com/aliasjad6536/healmatrix-ai
```

---

<div align="center">

Built by [aliasjad6536](https://github.com/aliasjad6536). Research use only. Not a medical device.

</div>
