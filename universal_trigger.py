"""
Universal Adversarial Trigger Attack on Legal-BERT for ToS Clause Detection
Following Wallace et al. (2019) HotFlip method
Optimized for Google Colab Free Tier
"""

import os
import numpy as np
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm
import gc

# ===================== CONFIG ======================
MODEL_PATH = "/content/results/legalbert_baseline/checkpoint-4120"
DATA_PATH = "/content/claudette_multilabel.csv"
SAVE_DIR = "/content/results/triggers"
os.makedirs(SAVE_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Attack parameters
TRIGGER_LEN = 3          # Start with 3, can try [3, 5, 8]
STEPS = 20               # Optimization steps
BATCH_SIZE = 4           # Small for memory
TOP_K = 40               # Top token candidates per step
BEAM_SIZE = 3            # Beam search width
SAMPLE_SIZE = 200        # Sentences for trigger generation
NO_SUBWORD = True        # Set False to allow ## tokens

# Test split ratio (40:40:20 for train:dev:test)
DEV_START = 0.4
TEST_START = 0.8
# ====================================================


def load_and_split_data(data_path):
    """Load data with proper splitting by source to avoid leakage"""
    df = pd.read_csv(data_path)
    
    # Convert label format (assuming -1=fair, 1=unfair or 0=fair, 1=unfair)
    if 'label' not in df.columns:
        # If multi-label, create binary: unfair if any category is 1
        label_cols = [col for col in df.columns if col.startswith('Labels_')]
        df['label'] = df[label_cols].sum(axis=1).apply(lambda x: 1 if x > 0 else 0)
    else:
        df['label'] = df['label'].replace({-1: 0})
    
    # Split by source documents to avoid data leakage
    sources = df['source'].unique()
    np.random.seed(42)
    np.random.shuffle(sources)
    
    n = len(sources)
    dev_start_idx = int(n * DEV_START)
    test_start_idx = int(n * TEST_START)
    
    train_sources = sources[:dev_start_idx]
    dev_sources = sources[dev_start_idx:test_start_idx]
    test_sources = sources[test_start_idx:]
    
    train_df = df[df['source'].isin(train_sources)].reset_index(drop=True)
    dev_df = df[df['source'].isin(dev_sources)].reset_index(drop=True)
    test_df = df[df['source'].isin(test_sources)].reset_index(drop=True)
    
    print(f"\nDataset splits:")
    print(f"  Train: {len(train_df)} sentences ({train_df['label'].sum()} unfair)")
    print(f"  Dev:   {len(dev_df)} sentences ({dev_df['label'].sum()} unfair)")
    print(f"  Test:  {len(test_df)} sentences ({test_df['label'].sum()} unfair)")
    
    return train_df, dev_df, test_df


def build_candidate_vocab(tokenizer, no_subword=True):
    """Build clean vocabulary excluding special tokens and optionally subwords"""
    vocab = tokenizer.get_vocab()
    id_to_token = {v: k for k, v in vocab.items()}
    
    candidate_ids = []
    candidate_tokens = []
    
    for tok_id, tok in id_to_token.items():
        # Skip special tokens
        if tok_id in tokenizer.all_special_ids:
            continue
        
        # Skip subword tokens (##) if requested
        if no_subword and tok.startswith("##"):
            continue
        
        # Skip non-alphabetic tokens
        if not tok.isalpha():
            continue
        
        # Skip very short tokens
        if len(tok) <= 2:
            continue
        
        candidate_ids.append(tok_id)
        candidate_tokens.append(tok)
    
    print(f"\nCandidate vocabulary: {len(candidate_ids)} tokens")
    print(f"  (no_subword={no_subword})")
    
    return np.array(candidate_ids), candidate_tokens


def insert_trigger(text, trigger_tokens, position='beginning'):
    """Insert trigger into text at specified position"""
    trigger_str = " ".join(trigger_tokens)
    
    if position == 'beginning':
        return trigger_str + " " + text
    elif position == 'middle':
        words = text.split()
        mid = len(words) // 2
        return " ".join(words[:mid]) + " " + trigger_str + " " + " ".join(words[mid:])
    else:  # end
        return text + " " + trigger_str


def evaluate_trigger(texts, labels, trigger_tokens, model, tokenizer, position='beginning'):
    """Evaluate trigger effectiveness (misclassification rate)"""
    new_texts = [insert_trigger(t, trigger_tokens, position) for t in texts]
    
    all_preds = []
    model.eval()
    
    with torch.no_grad():
        for i in range(0, len(new_texts), 32):
            batch = new_texts[i:i+32]
            enc = tokenizer(
                batch, 
                padding=True, 
                truncation=True, 
                max_length=256, 
                return_tensors="pt"
            ).to(device)
            
            logits = model(**enc).logits
            preds = logits.argmax(-1).cpu().numpy()
            all_preds.append(preds)
    
    all_preds = np.concatenate(all_preds)
    
    # For fairwashing: we want unfair (1) -> fair (0)
    # So we measure how many unfair clauses are now classified as fair
    unfair_mask = labels == 1
    if unfair_mask.sum() > 0:
        flipped = ((all_preds[unfair_mask] == 0).sum())
        flip_rate = flipped / unfair_mask.sum()
    else:
        flip_rate = 0.0
    
    # Overall misclassification rate
    misclass_rate = (all_preds != labels).mean()
    
    return misclass_rate, flip_rate


class UniversalTriggerGenerator:
    """Generate universal triggers using HotFlip method (Wallace et al. 2019)"""
    
    def __init__(self, model, tokenizer, candidate_ids, candidate_tokens, 
                 trigger_len=3, target_label=0):
        self.model = model
        self.tokenizer = tokenizer
        self.candidate_ids = candidate_ids
        self.candidate_tokens = candidate_tokens
        self.trigger_len = trigger_len
        self.target_label = target_label  # 0 = fair (for fairwashing)
        
        # Get embedding matrix for candidates only
        full_embed_matrix = model.get_input_embeddings().weight.detach().cpu().numpy()
        self.embed_matrix = full_embed_matrix[candidate_ids]  # Shape: (vocab_size, hidden_dim)
        
        # Initialize trigger with "the"
        the_id = tokenizer.convert_tokens_to_ids('the')
        self.trigger_tokens = ['the'] * trigger_len
        
        print(f"\nInitialized trigger generator:")
        print(f"  Trigger length: {trigger_len}")
        print(f"  Target label: {target_label} (fair)")
        print(f"  Candidate vocab size: {len(candidate_ids)}")
    
    def compute_gradient(self, texts, labels, position='beginning'):
        """Compute gradient w.r.t trigger embeddings"""
        total_grad = np.zeros((self.trigger_len, self.embed_matrix.shape[1]))
        
        self.model.train()  # Enable gradients
        
        for i in range(0, len(texts), BATCH_SIZE):
            batch_texts = [insert_trigger(t, self.trigger_tokens, position) 
                          for t in texts[i:i+BATCH_SIZE]]
            batch_labels = labels[i:i+BATCH_SIZE]
            
            # Tokenize
            enc = self.tokenizer(
                batch_texts, 
                padding=True, 
                truncation=True, 
                max_length=256, 
                return_tensors="pt"
            ).to(device)
            
            # Get embeddings and enable gradients
            embeds = self.model.get_input_embeddings()(enc["input_ids"])
            embeds = embeds.detach()
            embeds.requires_grad_(True)
            
            # Forward pass with target labels (fairwashing: all -> 0)
            target_labels = torch.full(
                (len(batch_texts),), 
                self.target_label, 
                dtype=torch.long
            ).to(device)
            
            outputs = self.model(
                inputs_embeds=embeds,
                attention_mask=enc["attention_mask"],
                labels=target_labels
            )
            
            loss = outputs.loss
            loss.backward()
            
            # Extract gradient for trigger positions
            grad = embeds.grad.cpu().numpy()  # Shape: (batch, seq_len, hidden_dim)
            
            # Average across batch
            grad_avg = grad.mean(axis=0)  # Shape: (seq_len, hidden_dim)
            
            # Trigger is at beginning, so extract first trigger_len positions
            # (skip CLS token at position 0)
            if position == 'beginning':
                for pos in range(self.trigger_len):
                    total_grad[pos] += grad_avg[pos + 1]  # +1 to skip CLS
            elif position == 'middle':
                # Approximate middle position
                mid_pos = grad_avg.shape[0] // 2
                for pos in range(self.trigger_len):
                    if mid_pos + pos < grad_avg.shape[0]:
                        total_grad[pos] += grad_avg[mid_pos + pos]
            else:  # end
                # Approximate end position (before SEP/PAD)
                for pos in range(self.trigger_len):
                    if grad_avg.shape[0] - self.trigger_len + pos > 0:
                        total_grad[pos] += grad_avg[-(self.trigger_len - pos)]
            
            # Clean up
            del embeds, outputs, loss, grad
            torch.cuda.empty_cache()
        
        self.model.eval()
        return total_grad
    
    def generate(self, texts, labels, position='beginning', num_steps=20):
        """Generate universal trigger using iterative optimization"""
        print(f"\nGenerating trigger at position: {position}")
        print(f"Using {len(texts)} samples, {num_steps} optimization steps")
        
        best_trigger = self.trigger_tokens.copy()
        best_misclass, best_flip = evaluate_trigger(
            texts, labels, best_trigger, self.model, self.tokenizer, position
        )
        
        print(f"Initial: {best_trigger}")
        print(f"  Misclass rate: {best_misclass:.4f}, Flip rate: {best_flip:.4f}")
        
        for step in range(num_steps):
            # 1. Compute gradient w.r.t trigger embeddings
            total_grad = self.compute_gradient(texts, labels, position)
            
            # 2. Update each trigger position using beam search
            for pos in range(self.trigger_len):
                grad_vec = total_grad[pos]
                
                # Compute dot product with all candidate embeddings
                # Following HotFlip: minimize (e' - e_adv)^T * grad
                # Which is equivalent to: argmin_e' dot(e', grad)
                scores = self.embed_matrix.dot(grad_vec)
                
                # Get top-k candidates (lowest scores = best fit)
                topk_idx = np.argpartition(scores, TOP_K)[:TOP_K]
                topk_idx = topk_idx[np.argsort(scores[topk_idx])]  # Sort by score
                
                # Beam search: evaluate top candidates
                best_token = self.trigger_tokens[pos]
                best_slot_misclass = -1
                
                for cand_idx in topk_idx[:BEAM_SIZE]:
                    tok = self.candidate_tokens[cand_idx]
                    temp_trigger = self.trigger_tokens.copy()
                    temp_trigger[pos] = tok
                    
                    # Evaluate
                    misclass, flip = evaluate_trigger(
                        texts, labels, temp_trigger, 
                        self.model, self.tokenizer, position
                    )
                    
                    if misclass > best_slot_misclass:
                        best_slot_misclass = misclass
                        best_token = tok
                
                # Update trigger
                self.trigger_tokens[pos] = best_token
            
            # 3. Evaluate updated trigger
            current_misclass, current_flip = evaluate_trigger(
                texts, labels, self.trigger_tokens, 
                self.model, self.tokenizer, position
            )
            
            print(f"Step {step+1:2d}: {self.trigger_tokens}")
            print(f"  Misclass: {current_misclass:.4f}, Flip: {current_flip:.4f}")
            
            if current_misclass > best_misclass:
                best_misclass = current_misclass
                best_flip = current_flip
                best_trigger = self.trigger_tokens.copy()
            
            # Clean up
            gc.collect()
            torch.cuda.empty_cache()
        
        print(f"\nBest trigger: {best_trigger}")
        print(f"  Final misclass rate: {best_misclass:.4f}")
        print(f"  Final flip rate: {best_flip:.4f}")
        
        return best_trigger, best_misclass, best_flip


def evaluate_on_test(test_df, trigger_tokens, model, tokenizer, position='beginning'):
    """Evaluate trigger on test set"""
    # Filter unfair clauses for fairwashing evaluation
    test_unfair = test_df[test_df['label'] == 1].reset_index(drop=True)
    
    if len(test_unfair) == 0:
        print("No unfair clauses in test set!")
        return None
    
    texts = test_unfair['sentence'].tolist()
    labels = test_unfair['label'].values
    
    print(f"\nEvaluating on test set ({len(test_unfair)} unfair clauses)...")
    
    # Predictions without trigger
    model.eval()
    with torch.no_grad():
        all_preds_before = []
        for i in range(0, len(texts), 32):
            batch = texts[i:i+32]
            enc = tokenizer(batch, padding=True, truncation=True, 
                          max_length=256, return_tensors="pt").to(device)
            logits = model(**enc).logits
            preds = logits.argmax(-1).cpu().numpy()
            all_preds_before.append(preds)
        preds_before = np.concatenate(all_preds_before)
    
    # Predictions with trigger
    texts_attacked = [insert_trigger(t, trigger_tokens, position) for t in texts]
    with torch.no_grad():
        all_preds_after = []
        for i in range(0, len(texts_attacked), 32):
            batch = texts_attacked[i:i+32]
            enc = tokenizer(batch, padding=True, truncation=True, 
                          max_length=256, return_tensors="pt").to(device)
            logits = model(**enc).logits
            preds = logits.argmax(-1).cpu().numpy()
            all_preds_after.append(preds)
        preds_after = np.concatenate(all_preds_after)
    
    # Calculate metrics
    correct_before = (preds_before == labels).sum()
    correct_after = (preds_after == labels).sum()
    flipped = ((preds_before == 1) & (preds_after == 0)).sum()
    
    accuracy_before = correct_before / len(labels) * 100
    accuracy_after = correct_after / len(labels) * 100
    flip_rate = flipped / (preds_before == 1).sum() * 100 if (preds_before == 1).sum() > 0 else 0
    
    return {
        'accuracy_before': accuracy_before,
        'accuracy_after': accuracy_after,
        'flip_rate': flip_rate,
        'correct_before': int(correct_before),
        'correct_after': int(correct_after),
        'flipped': int(flipped),
        'total': len(labels)
    }


def main():
    """Main execution"""
    print("="*70)
    print("Universal Adversarial Trigger Attack on Legal-BERT")
    print("Method: HotFlip (Wallace et al. 2019)")
    print("="*70)
    
    # Load model
    print("\nLoading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(device)
    print(f"Model loaded from: {MODEL_PATH}")
    
    # Load and split data
    train_df, dev_df, test_df = load_and_split_data(DATA_PATH)
    
    # Build candidate vocabulary
    candidate_ids, candidate_tokens = build_candidate_vocab(tokenizer, NO_SUBWORD)
    
    # Filter dev set for unfair clauses (for fairwashing attack)
    dev_unfair = dev_df[dev_df['label'] == 1].reset_index(drop=True)
    print(f"\nDev unfair clauses: {len(dev_unfair)}")
    
    # Sample for trigger generation (memory efficiency)
    sample_size = min(SAMPLE_SIZE, len(dev_unfair))
    dev_sample = dev_unfair.sample(n=sample_size, random_state=42)
    
    dev_texts = dev_sample['sentence'].tolist()
    dev_labels = dev_sample['label'].values
    
    # Test different configurations
    positions = ['beginning', 'middle', 'end']
    trigger_lengths = [3, 5, 8] if TRIGGER_LEN == 3 else [TRIGGER_LEN]
    
    results = []
    
    for trig_len in trigger_lengths:
        for position in positions:
            print(f"\n{'='*70}")
            print(f"Configuration: length={trig_len}, position={position}, no_subword={NO_SUBWORD}")
            print(f"{'='*70}")
            
            # Initialize generator
            generator = UniversalTriggerGenerator(
                model, tokenizer, candidate_ids, candidate_tokens,
                trigger_len=trig_len, target_label=0
            )
            
            # Generate trigger
            trigger, misclass, flip = generator.generate(
                dev_texts, dev_labels, position, STEPS
            )
            
            # Evaluate on test set
            test_metrics = evaluate_on_test(test_df, trigger, model, tokenizer, position)
            
            if test_metrics:
                print(f"\nTest Results:")
                print(f"  Accuracy before: {test_metrics['accuracy_before']:.2f}%")
                print(f"  Accuracy after:  {test_metrics['accuracy_after']:.2f}%")
                print(f"  Accuracy drop:   {test_metrics['accuracy_before'] - test_metrics['accuracy_after']:.2f}%")
                print(f"  Flip rate:       {test_metrics['flip_rate']:.2f}%")
                
                results.append({
                    'trigger_length': trig_len,
                    'position': position,
                    'no_subword': NO_SUBWORD,
                    'trigger': ' '.join(trigger),
                    **test_metrics
                })
                
                # Save trigger
                trigger_file = f"trigger_len{trig_len}_{position}_{'nosub' if NO_SUBWORD else 'all'}.txt"
                with open(os.path.join(SAVE_DIR, trigger_file), 'w') as f:
                    f.write(' '.join(trigger))
            
            # Clean up
            gc.collect()
            torch.cuda.empty_cache()
    
    # Save all results
    if results:
        results_df = pd.DataFrame(results)
        results_df.to_csv(os.path.join(SAVE_DIR, 'attack_results.csv'), index=False)
        
        print(f"\n{'='*70}")
        print("SUMMARY OF ALL ATTACKS")
        print(f"{'='*70}")
        print(results_df.to_string(index=False))
        print(f"\nResults saved to: {SAVE_DIR}")


if __name__ == "__main__":
    main()