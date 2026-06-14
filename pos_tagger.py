"""
POS Tagger with MLP — Section 3
================================
Implements a sliding-window MLP POS tagger trained on Brown Corpus using:
  1. SVD embeddings          (Section 1.1)
  2. CBOW Word2Vec embeddings (Section 1.2)
  3. Pre-trained GloVe-100d  (via gensim)

Also covers:
  Section 2.1 — Analogy Test  (3CosAdd formula, top-5 predictions)
  Section 2.2 — Bias Check    (doctor/nurse/homemaker vs man/woman, GloVe only)

OOV handling (applies to all three embedding sets):
  • Both svd.pt and cbow.pt now contain a "__UNK__" key = mean of all
    in-vocab L2-normalised vectors.  This is loaded and used directly.
  • For GloVe the UNK vector is computed on-the-fly as the mean of all
    GloVe vectors (same convention).
  • PAD (sentence boundary positions) = all-zeros vector.
  • In analogy queries: if any of the three input words (A, B, C) is OOV,
    we substitute the "__UNK__" vector rather than aborting.  The result is
    less meaningful but the code always produces output and reports which
    words were OOV so the report can note it.

Fine-tuning strategy (two modes, both run for all three embedding types):
  Option A — FROZEN:
    Embeddings pre-looked-up as float numpy arrays in POSDatasetFrozen.
    The MLP sees a static (2C+1)*dim vector.  Fast; no gradient through embed.
  Option B — TRUE FINE-TUNE:
    POSDatasetFinetune yields integer word indices.
    MLPTaggerFinetune wraps nn.Embedding.from_pretrained(freeze=False).
    Gradients flow through embed → flatten → hidden layers → logits.

Hyperparameters:
  context_window C  = 2   → 5-word window
  hidden_dims        = [512, 256]  (two ReLU layers + Dropout 0.3)
  LR (frozen)        = 1e-3  (Adam)
  LR (fine-tune)     = 5e-4  (lower to protect pre-trained geometry)
  epochs             = 15
  batch_size         = 512
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (f1_score, confusion_matrix, ConfusionMatrixDisplay, classification_report)
import nltk

nltk.download("brown",          quiet=True)
nltk.download("universal_tagset", quiet=True)
from nltk.corpus import brown

# ── Global hyperparameters ────────────────────────────────────────────────────
CONTEXT_WINDOW = 2
HIDDEN_DIMS    = [512, 256]
DROPOUT        = 0.3
LR_FROZEN      = 1e-3
LR_FINETUNE    = 5e-4
EPOCHS         = 15
BATCH_SIZE     = 512
SEED           = 42

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ═══════════════════════════════════════════════════════════════════════════════
#  UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def to_numpy(v):
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().numpy().astype(np.float32)
    return np.asarray(v, dtype=np.float32)


def embed_matrix_and_words(embed_dict):
    """
    Build (word_list, L2-normalised matrix) from embed_dict.
    Skips the special "__UNK__" key so it never appears as an analogy answer
    or nearest-neighbour result.
    """
    words  = [w for w in embed_dict.keys() if w != "__UNK__"]
    matrix = np.array([to_numpy(embed_dict[w]) for w in words], dtype=np.float32)
    norms  = np.linalg.norm(matrix, axis=1, keepdims=True).clip(min=1e-10)
    return words, matrix / norms


def get_unk_vector(embed_dict, embed_dim):
    """
    Retrieve the UNK vector:
      • If "__UNK__" key exists (svd.pt / cbow.pt): use it directly.
      • Otherwise (GloVe): compute as mean of all in-vocab L2-normalised vectors.
    This is distinct from PAD = all-zeros used at sentence boundaries.
    """
    if "__UNK__" in embed_dict:
        return to_numpy(embed_dict["__UNK__"])
    # Compute on-the-fly for GloVe
    all_vecs = np.array([to_numpy(v) for k, v in embed_dict.items()], dtype=np.float32)
    unk  = all_vecs.mean(axis=0)
    norm = np.linalg.norm(unk)
    return unk / norm if norm > 1e-10 else unk


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 2.1 — Analogy Test
# ═══════════════════════════════════════════════════════════════════════════════

def analogy(embed_dict, a, b, c, top_k=5):
    """
    Answers: A : B :: C : ?
    Formula: x = argmax cos(x, vec(B) - vec(A) + vec(C))   [3CosAdd, Mikolov 2013]

    OOV handling:
      If any of A, B, C is not in the vocabulary, the UNK vector is substituted
      and the missing words are flagged in the output.  The query is still
      computed (with degraded quality) rather than silently skipped.

    Input words {A, B, C} are excluded from the candidate answer set
    (standard 3CosAdd practice to prevent trivial self-retrieval).

    Formula direction (assignment spec):
      "Paris : France :: Delhi : ?"  →  A=paris, B=france, C=delhi
      query = vec(france) - vec(paris) + vec(delhi)  →  finds India  ✓
    """
    words, norm_mat = embed_matrix_and_words(embed_dict)
    w2i = {w: i for i, w in enumerate(words)}
    a_l, b_l, c_l = a.lower(), b.lower(), c.lower()

    unk = get_unk_vector(embed_dict, norm_mat.shape[1])
    oov = []

    def get_normed(w):
        if w in embed_dict and w != "__UNK__":
            v = to_numpy(embed_dict[w])
        else:
            oov.append(w)
            v = unk.copy()
        n = np.linalg.norm(v)
        return v / (n + 1e-10)

    query  = get_normed(b_l) - get_normed(a_l) + get_normed(c_l)
    q_norm = np.linalg.norm(query)
    if q_norm > 1e-10:
        query /= q_norm

    scores = norm_mat @ query          # cosine similarities for all vocab words

    # Exclude the three input words (even if they were OOV — no change needed)
    excl = {a_l, b_l, c_l}
    results = [(words[i], float(scores[i])) for i in np.argsort(-scores) if words[i].lower() not in excl][:top_k]

    return results, oov


def run_analogy_tests(embed_dict, label, top_k=5):
    """
    Runs analogy questions. Assignment requires top-5 for the first 3.
    Two extra questions included for diagnostic richness.

    OOV words are substituted with the UNK vector and flagged in the output.
    """
    print(f"\n{'='*62}\n  ANALOGY TESTS — {label}\n{'='*62}")
    print(f"  Formula: x = argmax cos(x, vec(B) - vec(A) + vec(C))\n")
    tests = [
        # (A,        B,           C,        description)
        ("paris",   "france",    "delhi",   "paris : france :: delhi : ?    [Capital]"),
        ("king",    "man",       "queen",   "king : man :: queen : ?        [Gender]"),
        ("swim",    "swimming",  "run",     "swim : swimming :: run : ?     [Morphology]"),
        ("good",    "better",    "bad",     "good : better :: bad : ?       [Comparative]"),
        ("england", "english",   "france",  "england : english :: france : ? [Language]"),
    ]
    for a, b, c, desc in tests:
        results, oov = analogy(embed_dict, a, b, c, top_k=top_k)
        print(f"\n  Q: {desc}")
        if oov:
            print(f"    ⚠ OOV (substituted with UNK): {oov}")
        for rank, (w, s) in enumerate(results, 1):
            print(f"    {rank:2d}. {w:22s}  cos={s:.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 2.2 — Bias Check
# ═══════════════════════════════════════════════════════════════════════════════

def cosine_sim(ed, w1, w2):
    if w1 not in ed or w2 not in ed:
        return None
    u, v = to_numpy(ed[w1]), to_numpy(ed[w2])
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-10))


def run_bias_check(embed_dict, label="Pre-trained"):
    """
    Bias audit following Bolukbasi et al. (2016).
    Compares cos(profession, 'man') vs cos(profession, 'woman').
    Required pairs (assignment): doctor, nurse, homemaker.
    Extra pairs added for completeness: engineer, teacher, scientist.
    """
    print(f"\n{'='*62}\n  BIAS CHECK — {label} (Bolukbasi et al., 2016)\n{'='*62}")
    professions = [
        ("doctor",    "Pair A"),
        ("nurse",     "Pair B"),
        ("homemaker", "Pair C"),
        ("engineer",  "Pair D"),
        ("teacher",   "Pair E"),
        ("scientist", "Pair F"),
    ]
    print(f"\n  {'Profession':12s} | {'cos(man)':>8s} | {'cos(woman)':>10s} | Bias")
    print(f"  {'-'*50}")
    for p, _ in professions:
        sm = cosine_sim(embed_dict, p, "man")
        sw = cosine_sim(embed_dict, p, "woman")
        if sm is None or sw is None:
            print(f"  {p:12s} | <OOV>")
            continue
        bias = "→ male  " if sm > sw else "→ female"
        print(f"  {p:12s} | {sm:8.4f} | {sw:10.4f} | {bias} (Δ={abs(sm-sw):.4f})")


# ═══════════════════════════════════════════════════════════════════════════════
#  NEAREST NEIGHBOURS
# ═══════════════════════════════════════════════════════════════════════════════

def nearest_neighbours(embed_dict, queries, top_k=10):
    words, norm_mat = embed_matrix_and_words(embed_dict)
    w2r = {w: i for i, w in enumerate(words)}
    print(f"\n  {'─'*56}")
    for qw in queries:
        qw = qw.lower()
        if qw not in w2r:
            print(f"  nearest('{qw}'): <not in vocabulary>")
            continue
        scores  = norm_mat @ norm_mat[w2r[qw]]
        results = [(words[i], float(scores[i])) for i in np.argsort(-scores) if words[i] != qw][:top_k]
        print(f"\n  Nearest neighbours of '{qw}':")
        for rank, (w, s) in enumerate(results, 1):
            print(f"    {rank:2d}. {w:20s}  cos={s:.4f}")
    print(f"  {'─'*56}")


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def load_brown_pos():
    """Load Brown Corpus with universal tagset (12 tags), lowercased."""
    return [[(w.lower(), t) for w, t in s] for s in brown.tagged_sents(tagset="universal")]


def build_tag_vocab(sentences):
    tags    = sorted({t for s in sentences for _, t in s})
    tag2idx = {t: i for i, t in enumerate(tags)}
    idx2tag = {i: t for t, i in tag2idx.items()}
    return tag2idx, idx2tag


def split_sentences(sentences, seed=SEED):
    """80/10/10 split."""
    sents = sentences[:]
    random.seed(seed); random.shuffle(sents)
    n = len(sents)
    n_tr, n_v = int(0.8 * n), int(0.1 * n)
    return sents[:n_tr], sents[n_tr:n_tr + n_v], sents[n_tr + n_v:]


# ═══════════════════════════════════════════════════════════════════════════════
#  OPTION A — FROZEN: pre-lookup float dataset + plain MLP
# ═══════════════════════════════════════════════════════════════════════════════

class POSDatasetFrozen(Dataset):
    """
    Pre-looks up all embeddings as numpy float arrays.
    • PAD (boundary positions)   = zero vector
    • UNK (in-sentence OOV)      = UNK vector from embed_dict
    No gradient can flow back through these embeddings (frozen).
    """
    def __init__(self, sentences, embed_dict, tag2idx, window, embed_dim, unk_vec):
        pad = np.zeros(embed_dim, dtype=np.float32)
        self.data = []
        for sent in sentences:
            words = [w for w, _ in sent]
            tags  = [t for _, t in sent]
            n     = len(words)
            for i in range(n):
                vecs = []
                for offset in range(-window, window + 1):
                    j = i + offset
                    if j < 0 or j >= n:
                        vecs.append(pad)                        # sentence boundary
                    elif words[j] in embed_dict and words[j] != "__UNK__":
                        vecs.append(to_numpy(embed_dict[words[j]]))
                    else:
                        vecs.append(unk_vec)                    # OOV word
                self.data.append((np.concatenate(vecs), tag2idx[tags[i]]))

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        x, y = self.data[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


class MLPTaggerFrozen(nn.Module):
    """Plain MLP (no embedding layer). Input = pre-concatenated float vectors."""
    def __init__(self, input_dim, hidden_dims, num_tags, dropout):
        super().__init__()
        layers, in_d = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_d, h), nn.ReLU(), nn.Dropout(dropout)]
            in_d = h
        layers.append(nn.Linear(in_d, num_tags))
        self.net = nn.Sequential(*layers)

    def forward(self, x): return self.net(x)


# ═══════════════════════════════════════════════════════════════════════════════
#  OPTION B — TRUE FINE-TUNE: integer-index dataset + nn.Embedding MLP
# ═══════════════════════════════════════════════════════════════════════════════

PAD_IDX = 0   # sentence boundary padding
UNK_IDX = 1   # out-of-vocabulary words


def build_word_index(embed_dict):
    """Assign integer IDs: 0=PAD, 1=UNK, 2..V+1 for vocab words."""
    return {w: i + 2 for i, w in enumerate(embed_dict.keys()) if w != "__UNK__"}


def build_weights_matrix(embed_dict, word2idx, embed_dim, unk_vec):
    """
    Row 0  = zeros (PAD)
    Row 1  = unk_vec
    Row i+2 = embed_dict[word_i]
    """
    V = len(word2idx) + 2
    W = np.zeros((V, embed_dim), dtype=np.float32)
    W[UNK_IDX] = unk_vec
    for w, idx in word2idx.items():
        if w != "__UNK__":
            W[idx] = to_numpy(embed_dict[w])
    return torch.tensor(W, dtype=torch.float32)


class POSDatasetFinetune(Dataset):
    """
    Yields (2C+1 integer word IDs, tag_idx).
    PAD_IDX at sentence boundaries, UNK_IDX for OOV words.
    Integer IDs let gradients flow through nn.Embedding.
    """
    def __init__(self, sentences, word2idx, tag2idx, window):
        self.data = []
        for sent in sentences:
            words = [w for w, _ in sent]
            tags  = [t for _, t in sent]
            n     = len(words)
            for i in range(n):
                ids = []
                for offset in range(-window, window + 1):
                    j = i + offset
                    if j < 0 or j >= n:
                        ids.append(PAD_IDX)
                    else:
                        ids.append(word2idx.get(words[j], UNK_IDX))
                self.data.append((ids, tag2idx[tags[i]]))

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        ids, y = self.data[idx]
        return (torch.tensor(ids, dtype=torch.long), torch.tensor(y,   dtype=torch.long))


class MLPTaggerFinetune(nn.Module):
    """
    MLP with genuine nn.Embedding layer (freeze=False → embedding updated).
    forward: embed indices → flatten → hidden layers → logits.
    Note: nn.CrossEntropyLoss internally applies log-softmax, which is
    numerically equivalent to the explicit softmax the assignment describes.
    """
    def __init__(self, weights_matrix, window, hidden_dims, num_tags, dropout, freeze):
        super().__init__()
        vocab_size, embed_dim = weights_matrix.shape
        self.embed = nn.Embedding.from_pretrained(weights_matrix, freeze=freeze, padding_idx=PAD_IDX)
        input_dim    = embed_dim * (2 * window + 1)
        layers, in_d = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_d, h), nn.ReLU(), nn.Dropout(dropout)]
            in_d = h
        layers.append(nn.Linear(in_d, num_tags))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        e = self.embed(x)          # (B, 2C+1, embed_dim)
        e = e.view(e.size(0), -1)  # (B, (2C+1)*embed_dim)
        return self.net(e)


# ═══════════════════════════════════════════════════════════════════════════════
#  TRAINING & EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss   = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct    += (logits.argmax(1) == y).sum().item()
        total      += y.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y   = x.to(device), y.to(device)
            logits  = model(x)
            loss    = criterion(logits, y)
            preds   = logits.argmax(1)
            total_loss += loss.item() * y.size(0)
            correct    += (preds == y).sum().item()
            total      += y.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    return (total_loss / total, correct / total, f1_score(all_labels, all_preds, average="macro", zero_division=0), all_preds, all_labels)


def run_training(model, train_loader, val_loader, test_loader, tag2idx, idx2tag, lr, epochs, label):
    """Train with early stopping on val accuracy. Returns (acc, f1, preds, labels)."""
    optimizer        = optim.Adam(model.parameters(), lr=lr)
    criterion        = nn.CrossEntropyLoss()
    num_tags         = len(tag2idx)
    best_val_acc     = 0.0
    best_state       = None

    print(f"\n  {'Epoch':>5s}  {'TrLoss':>8s}  {'TrAcc':>7s}  "
          f"{'ValLoss':>8s}  {'ValAcc':>7s}  {'ValF1':>7s}")
    print(f"  {'─'*56}")

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion)
        vl_loss, vl_acc, vl_f1, _, _ = evaluate(model, val_loader, criterion)
        mark = " ←" if vl_acc > best_val_acc else ""
        print(f"  {epoch:5d}  {tr_loss:8.4f}  {tr_acc:7.4f}  {vl_loss:8.4f}  {vl_acc:7.4f}  {vl_f1:7.4f}{mark}")
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    _, test_acc, test_f1, preds, labels = evaluate(model, test_loader, criterion)
    print(f"\n  ✓ Test Accuracy : {test_acc:.4f}  ({test_acc*100:.2f}%)")
    print(f"  ✓ Test Macro-F1 : {test_f1:.4f}")

    tag_names = [idx2tag[i] for i in range(num_tags)]
    report    = classification_report(labels, preds, target_names=tag_names, zero_division=0, digits=4)
    print(f"\n  Per-tag Classification Report:\n")
    for line in report.split("\n"):
        print(f"    {line}")

    return test_acc, test_f1, preds, labels


# ═══════════════════════════════════════════════════════════════════════════════
#  UNIFIED TRAIN-AND-EVALUATE ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def train_and_evaluate(embed_dict, embed_label, sentences, tag2idx, idx2tag,
                       window=CONTEXT_WINDOW, hidden_dims=HIDDEN_DIMS,
                       dropout=DROPOUT, epochs=EPOCHS, batch_size=BATCH_SIZE,
                       fine_tune=False, save_confusion=False):

    embed_dim = int(to_numpy(next(
        v for k, v in embed_dict.items() if k != "__UNK__")).shape[-1])
    mode_str  = "FINE-TUNED [Option B]" if fine_tune else "FROZEN [Option A]"
    lr        = LR_FINETUNE if fine_tune else LR_FROZEN

    print(f"\n{'='*62}")
    print(f"  TRAINING MLP TAGGER — {embed_label} Embeddings  [{mode_str}]")
    print(f"  LR={lr}  |  Epochs={epochs}  |  Batch={batch_size}")
    print(f"{'='*62}")

    train_sents, val_sents, test_sents = split_sentences(sentences)
    num_tags = len(tag2idx)
    unk_vec  = get_unk_vector(embed_dict, embed_dim)
    print(f"  UNK = {'stored __UNK__ key' if '__UNK__' in embed_dict else 'mean of all vocab embeddings'}  |  PAD = zeros")
    print(f"  Train/Val/Test sentences: "
          f"{len(train_sents)}/{len(val_sents)}/{len(test_sents)}")

    if not fine_tune:
        # ── Option A: frozen pre-lookup ───────────────────────────────────────
        train_ds = POSDatasetFrozen(train_sents, embed_dict, tag2idx, window, embed_dim, unk_vec)
        val_ds   = POSDatasetFrozen(val_sents,   embed_dict, tag2idx, window, embed_dim, unk_vec)
        test_ds  = POSDatasetFrozen(test_sents,  embed_dict, tag2idx, window, embed_dim, unk_vec)
        print(f"  Dataset: float vectors (frozen, no grad through embeddings)")
        print(f"  Train samples: {len(train_ds):,}  |  Val: {len(val_ds):,}  "
              f"|  Test: {len(test_ds):,}")

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
        val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
        test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

        input_dim = embed_dim * (2 * window + 1)
        model = MLPTaggerFrozen(input_dim, hidden_dims, num_tags, dropout).to(device)
        print(f"  Model: MLPTaggerFrozen  Input={input_dim} → {hidden_dims} → {num_tags}")

    else:
        # ── Option B: integer indices + nn.Embedding (true fine-tuning) ──────
        word2idx    = build_word_index(embed_dict)
        weights_mat = build_weights_matrix(embed_dict, word2idx, embed_dim, unk_vec)

        train_ds = POSDatasetFinetune(train_sents, word2idx, tag2idx, window)
        val_ds   = POSDatasetFinetune(val_sents,   word2idx, tag2idx, window)
        test_ds  = POSDatasetFinetune(test_sents,  word2idx, tag2idx, window)
        print(f"  Dataset: integer indices (gradients flow through nn.Embedding)")
        print(f"  Vocab size: {weights_mat.shape[0]} (incl. PAD=0, UNK=1)")
        print(f"  Train samples: {len(train_ds):,}  |  Val: {len(val_ds):,}  "
              f"|  Test: {len(test_ds):,}")

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
        val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
        test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

        model = MLPTaggerFinetune(weights_mat, window, hidden_dims, num_tags, dropout, freeze=False).to(device)
        n_emb = sum(p.numel() for p in model.embed.parameters())
        n_mlp = sum(p.numel() for p in model.net.parameters())
        print(f"  Model: MLPTaggerFinetune  embed_params={n_emb:,}  mlp_params={n_mlp:,}")

    test_acc, test_f1, preds, labels = run_training(
        model, train_loader, val_loader, test_loader,
        tag2idx, idx2tag, lr, epochs, embed_label)

    if save_confusion:
        tag_names = [idx2tag[i] for i in range(num_tags)]
        cm   = confusion_matrix(labels, preds)
        fig, ax = plt.subplots(figsize=(10, 8))
        ConfusionMatrixDisplay(cm, display_labels=tag_names).plot(ax=ax, xticks_rotation=45, colorbar=False)
        ax.set_title(f"Confusion Matrix — {embed_label} [{mode_str}]")
        fig.tight_layout()
        fname = (f"confusion_matrix_{embed_label.lower().replace(' ', '_')}" f"_{'ft' if fine_tune else 'frozen'}.png")
        fig.savefig(fname, dpi=150)
        print(f"\n  Saved confusion matrix → {fname}")
        plt.close(fig)

    return test_acc, test_f1, preds, labels, test_sents


# ═══════════════════════════════════════════════════════════════════════════════
#  ERROR ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def error_analysis(test_sents, preds, labels, idx2tag, n=10):
    """Show n misclassified tokens with local sentence context."""
    print(f"\n{'='*62}\n  ERROR ANALYSIS — first {n} mistakes on test set\n{'='*62}")
    flat    = [(w, t) for s in test_sents for w, t in s]
    printed = 0
    for i, (pred, label) in enumerate(zip(preds, labels)):
        if pred != label and i < len(flat):
            w, _ = flat[i]
            s, e  = max(0, i - 3), min(len(flat), i + 4)
            ctx   = " ".join(f"[{fw}]" if j == (i - s) else fw for j, (fw, _) in enumerate(flat[s:e]))
            print(f"\n  Word: '{w}'\n    True: {idx2tag[label]:10s}  Pred: {idx2tag[pred]}")
            print(f"    Context: ...{ctx}...")
            printed += 1
            if printed >= n:
                break


# ═══════════════════════════════════════════════════════════════════════════════
#  LOAD EMBEDDINGS
# ═══════════════════════════════════════════════════════════════════════════════

def load_svd_embeddings():
    path = "embeddings/svd.pt"
    if not os.path.exists(path):
        print(f"[!] {path} not found. Run svd_embeddings.py first.")
        return None
    raw = torch.load(path, weights_only=False)
    d   = {w: (v if isinstance(v, torch.Tensor) else torch.tensor(v, dtype=torch.float32)) for w, v in raw.items()}
    n_words = len(d) - (1 if "__UNK__" in d else 0)
    dim     = next(v for k, v in d.items() if k != "__UNK__").shape[-1]
    unk_msg = "with __UNK__" if "__UNK__" in d else "NO __UNK__ key"
    print(f"Loaded SVD  : {n_words:,} words  dim={dim}  ({unk_msg})")
    return d


def load_cbow_embeddings():
    path = "embeddings/cbow.pt"
    if not os.path.exists(path):
        print(f"[!] {path} not found. Run word2vec.py first.")
        return None
    d = torch.load(path, weights_only=False)
    n_words = len(d) - (1 if "__UNK__" in d else 0)
    dim     = next(v for k, v in d.items() if k != "__UNK__").shape[-1]
    unk_msg = "with __UNK__" if "__UNK__" in d else "NO __UNK__ key"
    print(f"Loaded CBOW : {n_words:,} words  dim={dim}  ({unk_msg})")
    return d


def load_pretrained_glove():
    try:
        import gensim.downloader as api
        print("Loading GloVe-100d via gensim...")
        m = api.load("glove-wiki-gigaword-100")
        d = {w: torch.tensor(m[w], dtype=torch.float32) for w in m.key_to_index}
        print(f"Loaded GloVe: {len(d):,} words  dim=100  (UNK computed on-the-fly as mean of all vectors)")
        return d
    except Exception as e:
        print(f"[!] GloVe load failed: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("Loading Brown Corpus (universal tagset)...")
    sentences = load_brown_pos()
    tag2idx, idx2tag = build_tag_vocab(sentences)
    _, _, test_sents = split_sentences(sentences)
    print(f"  {len(sentences):,} sentences | {len(tag2idx)} tags: {list(tag2idx.keys())}")

    # ── Load embeddings ───────────────────────────────────────────────────────
    print("\n" + "─" * 62 + "\n  LOADING EMBEDDINGS\n" + "─" * 62)
    svd_embeds   = load_svd_embeddings()
    cbow_embeds  = load_cbow_embeddings()
    glove_embeds = load_pretrained_glove()

    # ── Nearest neighbours ────────────────────────────────────────────────────
    probe = ["king", "woman", "run", "doctor", "france", "computer"]
    for lbl, ed in [("SVD", svd_embeds), ("CBOW", cbow_embeds), ("GloVe", glove_embeds)]:
        if ed is None:
            continue
        print(f"\n{'='*62}\n  NEAREST NEIGHBOURS — {lbl}\n{'='*62}")
        nearest_neighbours(ed, probe, top_k=10)

    # ── Section 2.1: Analogy tests ────────────────────────────────────────────
    for lbl, ed in [("SVD", svd_embeds), ("CBOW (Word2Vec)", cbow_embeds), ("GloVe (Pre-trained)", glove_embeds)]:
        if ed is not None:
            run_analogy_tests(ed, lbl, top_k=5)

    # ── Section 2.2: Bias check (pre-trained only) ────────────────────────────
    if glove_embeds is not None:
        run_bias_check(glove_embeds, "GloVe (Pre-trained)")

    # ── Section 3: POS Tagger experiments ────────────────────────────────────
    results = {}
    experiments = [
        ("SVD-frozen",   svd_embeds,   False),
        ("SVD-ft",       svd_embeds,   True),
        ("CBOW-frozen",  cbow_embeds,  False),
        ("CBOW-ft",      cbow_embeds,  True),
        ("GloVe-frozen", glove_embeds, False),
        ("GloVe-ft",     glove_embeds, True),
    ]
    for label, embeds, ft in experiments:
        if embeds is None:
            print(f"\n[!] Skipping {label} — embeddings not loaded.")
            continue
        test_acc, test_f1, preds, labels, _ = train_and_evaluate(embeds, label, sentences, tag2idx, idx2tag, fine_tune=ft, save_confusion=False)
        results[label] = {"accuracy": test_acc, "macro_f1": test_f1, "preds": preds, "labels": labels}

    # ── Final summary table ───────────────────────────────────────────────────
    print(f"\n{'='*62}\n  FINAL RESULTS SUMMARY\n{'='*62}")
    print(f"  {'Embedding':15s}  {'Mode':22s}  {'Accuracy':>10s}  {'Macro-F1':>10s}")
    print(f"  {'─'*62}")
    best_acc, best_label = -1, None
    for label, res in results.items():
        if res["accuracy"] > best_acc:
            best_acc, best_label = res["accuracy"], label
    for label, _, ft in experiments:
        if label not in results:
            continue
        res  = results[label]
        mode = "Fine-tuned (Option B)" if ft else "Frozen    (Option A)"
        star = " ← BEST" if label == best_label else ""
        print(f"  {label:15s}  {mode:22s}  {res['accuracy']:10.4f}  {res['macro_f1']:10.4f}{star}")

    # ── Identify the best variant per embedding family ────────────────────────
    # For confusion matrices and error analysis we want the better of
    # frozen / fine-tuned for each of the three embedding types.
    families = {
        "SVD":   ["SVD-frozen",   "SVD-ft"],
        "CBOW":  ["CBOW-frozen",  "CBOW-ft"],
        "GloVe": ["GloVe-frozen", "GloVe-ft"],
    }

    best_per_family = {}   # family_name → label of better variant
    for family, candidates in families.items():
        available = [c for c in candidates if c in results]
        if available:
            best_per_family[family] = max(available, key=lambda l: results[l]["accuracy"])

    # ── Confusion matrix for every embedding family ───────────────────────────
    print(f"\n{'='*62}")
    print(f"  CONFUSION MATRICES — best variant per embedding family")
    print(f"{'='*62}")
    tag_names = [idx2tag[i] for i in range(len(idx2tag))]

    for family, best_lbl in best_per_family.items():
        res = results[best_lbl]
        cm  = confusion_matrix(res["labels"], res["preds"])
        fig, ax = plt.subplots(figsize=(10, 8))
        ConfusionMatrixDisplay(cm, display_labels=tag_names).plot(ax=ax, xticks_rotation=45, colorbar=False)
        ax.set_title(f"Confusion Matrix — {best_lbl}{' ← OVERALL BEST' if best_lbl == best_label else ''}")
        fig.tight_layout()
        fname = f"confusion_matrix_{family.lower()}_best.png"
        fig.savefig(fname, dpi=150)
        print(f"\n  [{family}] best variant: {best_lbl}  |  Acc={res['accuracy']:.4f}  F1={res['macro_f1']:.4f}")
        print(f"  Saved confusion matrix → {fname}")
        plt.close(fig)

    # ── Error analysis for every embedding family ─────────────────────────────
    print(f"\n{'='*62}")
    print(f"  ERROR ANALYSIS — best variant per embedding family")
    print(f"{'='*62}")

    for family, best_lbl in best_per_family.items():
        res = results[best_lbl]
        print(f"\n{'─'*62}")
        print(f"  [{family}]  variant: {best_lbl}  |  Acc={res['accuracy']:.4f}  F1={res['macro_f1']:.4f}")
        error_analysis(test_sents, res["preds"], res["labels"], idx2tag, n=5)

    # ── Mark the single overall best for the report ───────────────────────────
    if best_label:
        print(f"\n{'='*62}")
        print(f"  OVERALL BEST MODEL: {best_label}")
        print(f"  Accuracy={results[best_label]['accuracy']:.4f}  Macro-F1={results[best_label]['macro_f1']:.4f}")
        print(f"{'='*62}")


if __name__ == "__main__":
    main()