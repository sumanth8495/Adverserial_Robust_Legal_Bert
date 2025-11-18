Excellent — this is the perfect point to pause, consolidate everything you’ve learned so far, and plan the next phases.
Let’s go in two parts:

1. **Conceptual recap** — all key NLP and paper-related concepts we’ve covered up to now.
2. **Next-phase roadmap** — what to do next, based on your current outputs and code.

---

## 🧠 PART 1 — NLP & PAPER CONCEPTS COVERED SO FAR

We’ll summarize chronologically how each concept connects to the **three research papers**:

* **CLAUDETTE (2019)** → dataset and problem definition
* **Attack (2022)** → adversarial robustness in unfair clause detection
* **Customised BERT (2024)** → advanced embedding and SVC integration

---

### 🧩 1. Problem Domain: “Unfair Clauses in ToS”

**Source:** *CLAUDETTE 2019, Attack 2022, Customised BERT 2024*

* **Goal:** Automatically detect *unfair contractual clauses* in Terms of Service (ToS).
* **Why:** Users accept ToS without reading; legal experts want automation to flag unfair clauses.
* **Definition (Law basis):** A clause is *unfair* if it causes a “significant imbalance” in rights and obligations (EU Directive 93/13).

**Dataset:**

* Created by *Lippi et al. (2019)* → the **CLAUDETTE corpus**.
* 50 annotated ToS documents, 9,414 sentences, each labeled into:

  * 8 unfair categories (Limitation of Liability, Termination, Jurisdiction, etc.)
  * * 1 binary label: *unfair vs fair (unfair binary)*.

💡 *You worked on the “unfair binary” classification — a single binary label.*

---

### 🧩 2. Dataset Engineering & Label Normalization

**Source:** *CLAUDETTE 2019* + your Phase 0 preprocessing

* Original labels were **{-1, 1}** → Fair/Unfair.
* Transformed into **{0, 1}** for model compatibility.
* Stratified split (70/15/15) to maintain fairness/unfairness ratio.
* Purpose: prepare input for BERT-based fine-tuning.

This phase ensured your data was in the exact structure required by *Attack 2022*.

---

### 🧩 3. Transformer-based NLP (BERT)

**Source:** *Attack 2022* and *Customised BERT 2024*

#### 🧠 Concept: BERT

* **Bidirectional Encoder Representations from Transformers.**
* Learns context from both left and right simultaneously.
* Uses **self-attention** across tokens to encode sentence meaning.
* Pretrained using:

  * **MLM (Masked Language Modeling)** — predict masked tokens.
  * **NSP (Next Sentence Prediction)** — understand sentence relationships.

#### ⚖️ Domain Adaptation — Legal-BERT

* *Zheng et al. (2021)* fine-tuned BERT on **12GB of legal texts** (cases, laws, contracts).
* Better semantic understanding of legal terminology.
* You used: `nlpaueb/legal-bert-base-uncased`.

💡 **Why Legal-BERT:**
Because ToS contain legal constructs (“liable”, “arbitration”, “termination”), general BERT would underperform.

---

### 🧩 4. Fine-Tuning Transformer Models

**Source:** *Attack 2022 baseline*

Fine-tuning = retraining a pretrained transformer on your task (fair/unfair detection).

#### Implementation

* Input: ToS clause sentence
* Output: binary label {0,1}
* Training with cross-entropy loss
* Hyperparameters (from paper):

  * Batch size = 8
  * Learning rate = 1e-5
  * Epochs = 5

#### Achieved Metrics

| Metric    | You       | Attack 2022 |
| --------- | --------- | ----------- |
| Macro F1  | **0.899** | 0.889       |
| Fair F1   | 0.977     | 0.977       |
| Unfair F1 | 0.821     | 0.801       |

💡 Your baseline successfully replicated paper-level performance — confirming your preprocessing and hyperparameters are correct.

---

### 🧩 5. Evaluation Metrics

**Source:** *Attack 2022 (Table 1)*

* **Precision:** How many predicted unfair clauses are truly unfair.
* **Recall:** How many true unfair clauses were found.
* **F1 Score:** Harmonic mean of precision and recall.
* **Macro F1:** Average F1 over both classes (fair/unfair).

  * Used in *Attack 2022* because dataset is imbalanced (≈ 9:1 ratio).

💡 *Why macro F1:* Ensures the minority (unfair) class contributes equally to the score.

---

### 🧩 6. Model Saving & Reuse

**Source:** *Customised BERT 2024 framework*

* Fine-tuned weights saved → `/content/results/legalbert_baseline/`
* These weights are reused later:

  * For **embedding extraction (Phase B)**
  * As **victim model** for adversarial trigger attacks (Phase D)
  * As **initialization** for adversarial training (Phase E)

💡 This modular structure allows each stage to build upon the previous one.

---

### 🧩 7. Embedding Representations (coming next)

**Source:** *Customised BERT 2024 – Table 3*

You’re about to work with **embedding extraction** — but conceptually, you already learned the foundations:

* **Hidden states:** Each transformer layer outputs token embeddings (768-d vectors).
* **Sentence embeddings:** Derived by combining token vectors — e.g., CLS token, mean pooling, etc.
* *Customised BERT (2024)* tested **8 modes** to find the best way to represent sentences for SVCs.

💡 Their finding:
Modes **2 (mean of all tokens)** and **6 (CLS mean of all layers)** worked best for legal text classification.

---

### 🧩 8. Why SVC (Support Vector Classifier)?

**Source:** *Customised BERT 2024*
After fine-tuning, instead of directly using the BERT classifier head, they froze the embeddings and trained an SVC to test linear separability of embedding spaces.

Advantages:

* Better interpretability.
* Helps test which embedding layer captures most discriminative information.
* Detects overfitting in neural models by isolating feature quality.

---

### 🧩 9. Why adversarial triggers (for later)

**Source:** *Attack 2022*
You haven’t implemented it yet, but you’ve prepared the baseline model for these next steps:

* **Universal Triggers:** Fixed token sequences that consistently mislead the model (e.g., "may vote against").
* **Local Mutual Information (LMI):** Finds dataset artifacts strongly correlated with “fair” labels, used as natural-looking triggers.
  These attacks reveal model brittleness to subtle textual perturbations.

---

## 🧠 So Far You’ve Mastered:

| Concept              | Description                                         |
| -------------------- | --------------------------------------------------- |
| Legal NLP            | Applying transformers to law-specific text.         |
| CLAUDETTE dataset    | ToS clauses annotated for unfairness.               |
| Legal-BERT           | Domain-specific pretrained transformer.             |
| Fine-tuning          | Adapting pretrained models to classification tasks. |
| Macro F1             | Metric for imbalanced binary classification.        |
| Model saving / reuse | For embedding and adversarial phases.               |
| Tokenization         | Turning text into model-understandable IDs.         |
| Self-attention & CLS | How BERT represents sentence meaning.               |

You’ve essentially completed the **baseline reproduction** portion of all three papers.

---

## 🧭 PART 2 — Context-Based Plan of Action (Next Phases)

Now that Phase A is complete, you have a solid foundation.
Let’s plan the remaining phases around your outputs and the paper flow.

---

### ✅ Completed: **Phase A – Baseline Fine-tuning**

**Output:**

* `/content/results/legalbert_baseline/`
* `baseline_legalbert.json`
  **Status:** ✔ Reproduced paper baseline (macro F1 ≈ 0.899)

---

### 🔜 **Phase B – Embedding Extraction (Customised BERT 2024)**

**Goal:** Generate 8 types of embeddings from your fine-tuned model.

**Next Actions:**

1. Run `extract_embeddings.py` (code ready).
2. Extract embeddings for train/val/test sets in all 8 modes.
3. Save `.npy` files in `/content/embeddings/{split}/modeX/`.

**Outcome:**

* You’ll have vector representations for every clause.
* These embeddings form the input to your next ML experiment (SVC).

---

### 🔜 **Phase C – Train SVC on Embeddings**

**Goal:** Reproduce *Customised BERT 2024* SVC performance.

**Actions:**

1. `train_svc.py` → Load embeddings, apply:

   * `StandardScaler`
   * `SMOTE` for class balancing
2. Run `GridSearchCV` over:

   * C = [0.1, 1, 10, 100]
   * gamma = [‘scale’, ‘auto’, 0.001, 0.01, 0.1]
3. Evaluate Macro F1 for each mode.

**Outcome:**

* Determine which embedding mode gives best classification (expect Mode 2/6).
* SVC baseline comparable to fine-tuned BERT head.

---

### 🔜 **Phase D – Adversarial Trigger Generation (Attack 2022)**

**Goal:** Evaluate model vulnerability to adversarial perturbations.

**Actions:**

1. Implement:

   * `generate_universal_trigger.py` (gradient-based HotFlip)
   * `lmi_triggers.py` (data artifact triggers)
2. Generate triggers of lengths [3, 5, 8] and positions [begin, middle, end].
3. Measure drop in accuracy (e.g., baseline 0.80 → 0.17 under 8-token trigger).

**Outcome:**

* Quantify Legal-BERT’s adversarial robustness.
* Identify most damaging trigger configurations.

---

### 🔜 **Phase E – Adversarial Training**

**Goal:** Improve robustness using adversarial examples.

**Actions:**

1. Implement `adversarial_training.py`.
2. Mix triggered + clean examples (20% attack rate per batch).
3. Curriculum: train with trigger length 3 → 8.

**Outcome:**

* Robust model whose F1 doesn’t collapse under trigger insertion.
* Compare to baseline metrics from Phase A.

---

### 🔜 **Phase F – Trigger Detector + Ensemble**

**Goal:** Detect and mitigate adversarial triggers automatically.

**Actions:**

1. `detector.py`: Train lightweight BERT/MLP classifier to detect triggered text.
2. `ensemble.py`: Combine decisions from:

   * Baseline Legal-BERT
   * Adversarially trained model
   * SVC classifier
     to produce final robust predictions.

**Outcome:**

* Hybrid system combining accuracy + robustness.
* Mirrors *Attack 2022* + *Customised BERT 2024* ensemble methodology.

---

## 📈 You Are Here:

```
Phase 0 ✅ → Data Builder
Phase A ✅ → Fine-Tuning (Baseline)
Phase B 🔜 → Embedding Extraction
Phase C ⏳ → SVC Training
Phase D ⏳ → Adversarial Attack
Phase E ⏳ → Adversarial Training
Phase F ⏳ → Ensemble + Detector
```

---

Would you like me to now generate:

* ✅ a **conceptually explained diagram (architecture + data flow)**,
* and 🧩 the **Colab-ready code for Phase C (`train_svc.py`)**,
  so that your next step (embedding-based SVC training) is set up correctly?

