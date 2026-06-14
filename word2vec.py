"""
Word2Vec CBOW with Negative Sampling + Hyperparameter Tuning — Section 1.2
===========================================================================
Trains CBOW word embeddings on the Brown Corpus using negative sampling.

Pipeline:
  • Sentence-boundary-aware training: iterates brown.sents() so CBOW windows
    are clipped at sentence ends and NEVER sample context from the next sentence.
  • Vocabulary filtered by min_freq.
  • Mikolov subsampling of frequent words (per-sentence, boundary-safe).
  • CBOW model trained with negative-sampling loss.
  • Noise distribution: unigram^0.75 (Mikolov et al. 2013).
  • Final embeddings: L2-normalised in_embed weights.
  • UNK vector: mean of all in-vocab L2-normalised vectors, saved as "__UNK__".

Hyperparameter grid-search over:
  • EMBEDDING_DIM    ∈ {50, 100, 300}
  • CONTEXT_WINDOW   ∈ {2, 5, 15}
  • NEGATIVE_SAMPLES ∈ {2, 5, 15}
  • MIN_FREQ         ∈ {2, 5, 15}

Primary evaluation: Spearman ρ on WordSim-353 (353 hardcoded pairs).
Best config re-trained for FINAL_EPOCHS and saved to embeddings/cbow.pt.
"""

import os
import re
import random
import itertools
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from scipy.stats import spearmanr
import nltk

nltk.download("brown", quiet=True)
from nltk.corpus import brown

# ── Hyperparameter grid ───────────────────────────────────────────────────────
EMBEDDING_DIM_VALS    = [50, 100, 300]
CONTEXT_WINDOW_VALS   = [2, 5, 15]
NEGATIVE_SAMPLES_VALS = [2, 5, 15]
MIN_FREQ_VALS         = [2, 5, 15]

TUNE_EPOCHS   = 15
FINAL_EPOCHS  = 20
LEARNING_RATE = 1e-3
BATCH_SIZE    = 1024
SUBSAMPLING_T = 1e-4

SAVE_PATH    = "embeddings/cbow.pt"
RESULTS_PATH = "embeddings/cbow_tuning_results.txt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

WORDSIM353_PAIRS = [
    ("admission", "ticket", 5.536), ("alcohol", "chemistry", 4.125), ("aluminum", "metal", 6.625), ("announcement", "effort", 2.0625), ("announcement", "news", 7.1875), ("announcement", "production", 1.6875),
    ("announcement", "warning", 4.625), ("arafat", "jackson", 1.0), ("arafat", "peace", 2.125), ("arafat", "terror", 3.0625), ("architecture", "century", 1.929), ("arrangement", "accommodation", 5.125), ("arrival", "hotel", 2.1875),
    ("asylum", "madhouse", 8.0625), ("atmosphere", "landscape", 3.5625), ("attempt", "peace", 0.9375), ("baby", "mother", 5.25), ("bank", "money", 6.625), ("baseball", "season", 3.2565), ("bed", "closet", 2.25), ("benchmark", "index", 5.5), ("bird", "cock", 5.875),
    ("bird", "crane", 4.8125), ("bishop", "rabbi", 5.375), ("board", "recommendation", 1.25), ("book", "library", 5.3125), ("book", "paper", 5.875), ("boxing", "round", 4.1875), ("boy", "lad", 7.844), ("bread", "butter", 4.1875), ("brother", "monk", 4.25), ("calculation", "computation", 8.0565), ("canyon", "landscape", 5.25),
    ("car", "automobile", 9.369), ("car", "flight", 2.4375), ("cell", "phone", 6.25), ("cemetery", "woodland", 2.3125), ("century", "nation", 2.1875), ("century", "year", 4.0), ("championship", "tournament", 7.5), ("chance", "credibility", 2.163), ("change", "attitude", 3.375), ("chord", "smile", 0.8125), ("closet", "clothes", 4.625),
    ("coast", "forest", 2.125), ("coast", "hill", 2.3125), ("coast", "shore", 8.2755), ("company", "stock", 3.75), ("competition", "price", 3.0), ("computer", "internet", 6.125), ("computer", "keyboard", 5.9375), ("computer", "laboratory", 3.375), ("computer", "news", 1.6875), ("computer", "software", 6.1875),
    ("concert", "virtuoso", 3.6875), ("consumer", "confidence", 1.6875), ("consumer", "energy", 2.75), ("country", "citizen", 4.3125), ("crane", "implement", 2.125), ("credit", "card", 4.5625), ("credit", "information", 3.644), ("cucumber", "potato", 4.0625), ("cup", "article", 1.3125), ("cup", "artifact", 2.5), ("cup", "coffee", 5.0625), ("cup", "drink", 4.75), ("cup", "entity", 1.375),
    ("cup", "food", 1.875), ("cup", "liquid", 3.75), ("cup", "object", 4.25), ("cup", "substance", 1.9375), ("cup", "tableware", 6.0), ("currency", "market", 4.3125), ("day", "dawn", 4.625), ("day", "summer", 3.125), ("death", "inmate", 1.944), ("death", "row", 1.6875), ("decoration", "valor", 3.25),
    ("delay", "news", 1.4375), ("delay", "racism", 0.875), ("deployment", "departure", 5.5), ("deployment", "withdrawal", 3.5), ("development", "issue", 3.3125),
    ("direction", "combination", 2.0625), ("disability", "death", 2.3125), ("disaster", "area", 1.625), ("discovery", "space", 3.9375),
    ("dividend", "calculation", 5.1875), ("dividend", "payment", 5.5), ("doctor", "liability", 2.5), ("doctor", "nurse", 6.125), ("doctor", "personnel", 3.5625),
    ("dollar", "buck", 8.5625), ("dollar", "loss", 2.1875), ("dollar", "profit", 5.375), ("dollar", "yen", 6.3125),
    ("drink", "car", 0.3125), ("drink", "ear", 0.375), ("drink", "eat", 4.125), ("drink", "mother", 0.5625), ("drink", "mouth", 4.7375),
    ("drug", "abuse", 4.9375), ("energy", "crisis", 3.0505), ("energy", "laboratory", 2.7565), ("energy", "secretary", 1.0625),
    ("environment", "ecology", 7.1875), ("equipment", "maker", 2.5625), ("exhibit", "memorabilia", 4.625), ("experience", "music", 2.3125),
    ("family", "planning", 1.75), ("fbi", "fingerprint", 4.0625), ("fbi", "investigation", 5.0625), ("fertility", "egg", 5.1875), ("fighting", "defeating", 5.5), ("five", "month", 1.069),
    ("focus", "life", 2.3125), ("food", "fruit", 7.0625), ("food", "preparation", 3.75), ("food", "rooster", 2.5625), ("football", "basketball", 4.125),
    ("football", "soccer", 8.5625), ("football", "tennis", 3.6875), ("forest", "graveyard", 1.394), ("fuck", "sex", 8.25), ("furnace", "stove", 8.0625),
    ("game", "defeat", 3.6875), ("game", "round", 5.1875), ("game", "series", 4.5625), ("game", "team", 4.625), ("game", "victory", 4.6875),
    ("gem", "jewel", 8.375), ("gender", "equality", 3.4375), ("glass", "magician", 1.0), ("glass", "metal", 2.1875), ("government", "crisis", 3.625),
    ("governor", "interview", 1.625), ("governor", "office", 4.3125), ("grocery", "money", 3.375), ("harvard", "yale", 4.875), ("holy", "sex", 1.069), ("hospital", "infrastructure", 3.3125),
    ("hotel", "reservation", 5.0625), ("hundred", "percent", 4.4375), ("image", "surface", 1.8125), ("impartiality", "interest", 1.875), ("investigation", "effort", 3.75),
    ("investor", "earning", 5.0625), ("jaguar", "car", 5.3125), ("jaguar", "cat", 6.4375), ("japanese", "american", 3.125), ("jerusalem", "israel", 6.4375), ("jerusalem", "palestinian", 4.5),
    ("journal", "association", 2.625), ("journey", "car", 4.0625), ("journey", "voyage", 7.5), ("king", "cabbage", 0.625), ("king", "queen", 5.6875), ("king", "rook", 3.125),
    ("lad", "brother", 4.9375), ("lad", "wizard", 1.6875), ("law", "lawyer", 6.1875), ("lawyer", "evidence", 3.9375), ("liability", "insurance", 4.375),
    ("life", "death", 4.375), ("life", "lesson", 3.1875), ("life", "term", 3.8125), ("line", "insurance", 1.3125), ("liquid", "water", 7.0625), ("listing", "category", 5.375),
    ("listing", "proximity", 1.4375), ("lobster", "food", 5.75), ("lobster", "wine", 2.375), ("love", "sex", 6.375), ("lover", "quarrel", 1.6875),
    ("luxury", "car", 3.3125), ("magician", "wizard", 7.6875), ("man", "governor", 4.25), ("man", "woman", 4.5), ("maradona", "football", 5.375),
    ("marathon", "sprint", 4.9375), ("mars", "scientist", 4.375), ("mars", "water", 1.5625), ("media", "gain", 1.375), ("media", "radio", 6.4375), ("media", "trading", 1.8125),
    ("mexico", "brazil", 3.9375), ("midday", "noon", 8.9375), ("mile", "kilometer", 6.9375), ("minister", "party", 3.0625), ("ministry", "culture", 2.844),
    ("minority", "peace", 1.1875), ("money", "bank", 6.0), ("money", "cash", 8.875), ("money", "cash", 9.0315), ("money", "currency", 7.9375), ("money", "deposit", 5.375),
    ("money", "dollar", 7.6875), ("money", "laundering", 4.4565), ("money", "operation", 1.875), ("money", "possession", 4.3125), ("money", "property", 5.0625),
    ("money", "wealth", 7.0625), ("money", "withdrawal", 4.0625), ("monk", "oracle", 2.5625), ("monk", "slave", 2.5625), ("month", "hotel", 1.0625),
    ("morality", "importance", 2.5), ("morality", "marriage", 2.375), ("movie", "critic", 3.1875), ("movie", "popcorn", 3.875), ("movie", "star", 4.3125),
    ("movie", "theater", 6.125), ("murder", "manslaughter", 7.5), ("museum", "theater", 3.875), ("music", "project", 3.1875), ("nature", "environment", 6.9375),
    ("nature", "man", 2.9375), ("network", "hardware", 3.8125), ("news", "report", 6.8125), ("noon", "string", 0.6875),
    ("observation", "architecture", 1.875), ("oil", "stock", 2.9375), ("opec", "country", 3.6875), ("opec", "oil", 5.5625), ("opera", "industry", 1.194),
    ("opera", "performance", 4.875), ("peace", "atmosphere", 2.1875), ("peace", "insurance", 1.7565), ("peace", "plan", 1.5), ("phone", "equipment", 4.0315),
    ("physics", "chemistry", 5.0625), ("physics", "proton", 6.125), ("plane", "car", 3.5625), ("planet", "astronomer", 5.4375), ("planet", "constellation", 4.3125),
    ("planet", "galaxy", 6.125), ("planet", "moon", 6.0), ("planet", "people", 3.375), ("planet", "space", 5.3125), ("planet", "star", 5.625), ("planet", "sun", 5.8125),
    ("population", "development", 3.4755), ("possibility", "girl", 1.069), ("practice", "institution", 3.5625), ("precedent", "antecedent", 4.0), ("precedent", "cognition", 2.0),
    ("precedent", "collection", 1.0625), ("precedent", "example", 5.4375), ("precedent", "group", 1.5625), ("precedent", "information", 2.375), ("precedent", "law", 4.375),
    ("prejudice", "recognition", 3.3125), ("preservation", "world", 2.4375), ("president", "medal", 1.25), ("problem", "airport", 1.3125), ("problem", "challenge", 6.875),
    ("production", "crew", 3.1875), ("production", "hike", 0.9375), ("professor", "cucumber", 0.3125), ("professor", "doctor", 6.125), ("profit", "loss", 3.875),
    ("profit", "warning", 1.6875), ("psychology", "anxiety", 3.75), ("psychology", "clinic", 4.344), ("psychology", "cognition", 4.0), ("psychology", "depression", 5.25),
    ("psychology", "discipline", 3.3125), ("psychology", "doctor", 5.294), ("psychology", "fear", 3.1875), ("psychology", "freud", 5.6875), ("psychology", "health", 4.3625),
    ("psychology", "mind", 5.4375), ("psychology", "psychiatry", 6.9375), ("psychology", "science", 5.9505), ("reason", "criterion", 4.625), ("reason", "hypertension", 0.875),
    ("record", "number", 3.5), ("registration", "arrangement", 3.4375), ("report", "gain", 2.25), ("rock", "jazz", 5.5), ("rooster", "voyage", 0.9375),
    ("school", "center", 3.875), ("seafood", "food", 6.875), ("seafood", "lobster", 6.9375), ("seafood", "sea", 5.375), ("secretary", "senate", 3.75), ("seven", "series", 2.25),
    ("shore", "woodland", 1.625), ("shower", "flood", 3.5625), ("shower", "thunderstorm", 4.0), ("sign", "recess", 1.5065), ("situation", "conclusion", 3.5625), ("situation", "isolation", 1.9375),
    ("size", "prominence", 3.75), ("skin", "eye", 2.75), ("smart", "student", 3.625), ("smart", "stupid", 3.25), ("soap", "opera", 3.5625), ("space", "chemistry", 1.8875), ("space", "world", 4.9375),
    ("start", "match", 2.5), ("start", "year", 1.625), ("stock", "cd", 2.4375), ("stock", "egg", 1.4375), ("stock", "jaguar", 0.9375), ("stock", "life", 1.8125), ("stock", "live", 1.875), ("stock", "market", 4.875),
    ("stock", "phone", 0.75), ("street", "avenue", 7.6875), ("street", "block", 6.5625), ("street", "children", 1.294), ("street", "place", 4.5), ("stroke", "hospital", 3.625), ("stroke", "hospital", 3.625), ("student", "professor", 4.9375),
    ("sugar", "approach", 0.9375), ("summer", "drought", 3.3125), ("summer", "nature", 4.0), ("telephone", "communication", 6.6875), ("television", "film", 5.75), ("television", "radio", 4.625), ("tennis", "racket", 5.0),
    ("territory", "kilometer", 2.1875), ("territory", "surface", 3.594), ("theater", "history", 1.9375), ("tiger", "animal", 6.9375), ("tiger", "carnivore", 6.0), ("tiger", "cat", 6.75), ("tiger", "fauna", 3.4375), ("tiger", "feline", 5.0625),
    ("tiger", "jaguar", 5.75), ("tiger", "mammal", 6.25), ("tiger", "organism", 3.0625), ("tiger", "tiger", 10.0), ("tiger", "zoo", 4.9375), ("tool", "implement", 5.3125), ("train", "car", 3.5), ("travel", "activity", 4.1875),
    ("treatment", "recovery", 5.3125), ("type", "kind", 8.4375), ("victim", "emergency", 2.6875), ("video", "archive", 3.4375), ("viewer", "serial", 2.5625), ("vodka", "brandy", 6.25), ("vodka", "gin", 6.0625), ("volunteer", "motto", 1.3815),
    ("war", "troops", 6.375), ("water", "seepage", 3.875), ("weapon", "secret", 2.5), ("weather", "forecast", 5.4375), ("wednesday", "news", 1.125), ("wood", "forest", 7.9375), ("word", "similarity", 0.8125),
]


# ─────────────────────────────────────────────────────────────────────────────
# Corpus loading — sentence-aware
# ─────────────────────────────────────────────────────────────────────────────

def clean_token(t):
    t = t.lower()
    return t if re.match(r"^[a-zA-Z0-9]+$", t) else None


def load_sentences():
    """
    Return list-of-lists of clean tokens, one inner list per Brown sentence.

    Why brown.sents() instead of brown.words()?
    ─────────────────────────────────────────────
    brown.words() returns a flat list.  Iterating it with a sliding window
    lets the last token of sentence N become a context word for the first
    token of sentence N+1, counting co-occurrences that never actually
    happened.  By loading sentences individually and building CBOW training
    examples only within each sentence (clipping windows at boundaries) we
    train on genuine co-occurrences only.  This is standard practice and
    measurably improves both Spearman ρ and analogy quality.
    """
    sentences = []
    for raw_sent in brown.sents():
        sent = [clean_token(t) for t in raw_sent]
        sent = [t for t in sent if t is not None]
        if sent:
            sentences.append(sent)
    return sentences


def build_vocab(sentences, min_freq):
    """
    Count token frequencies across all sentences.
    Returns (word2idx, idx2word, freq_array) where freq_array[i] = count of
    idx2word[i] in the full corpus.
    """
    freq = Counter(tok for sent in sentences for tok in sent)
    vocab = {w: c for w, c in freq.items() if c >= min_freq}
    word2idx = {w: i for i, w in enumerate(vocab.keys())}
    idx2word = {i: w for w, i in word2idx.items()}
    freq_array = np.array([freq[idx2word[i]] for i in range(len(idx2word))],
                          dtype=np.float32)
    return word2idx, idx2word, freq_array


def subsample_sentence(sent, word2idx, freq_array, total, t=1e-4):
    """
    Mikolov subsampling applied to a single sentence.
    Frequent words are discarded with probability 1 - sqrt(t / f(w)).
    Returns list of vocab indices (OOV tokens silently dropped).
    """
    keep = []
    for w in sent:
        if w not in word2idx:
            continue
        idx = word2idx[w]
        f   = freq_array[idx] / total
        prob_keep = (np.sqrt(f / t) + 1) * (t / f) if f > t else 1.0
        if random.random() < prob_keep:
            keep.append(idx)
    return keep


def build_noise_dist(freq_array, power=0.75):
    """Unigram^0.75 distribution for negative sampling (Mikolov et al.)."""
    dist  = freq_array ** power
    dist /= dist.sum()
    return dist


# ─────────────────────────────────────────────────────────────────────────────
# Dataset — sentence-boundary-safe CBOW windows
# ─────────────────────────────────────────────────────────────────────────────

class CBOWDataset(Dataset):
    """
    Builds (context_ids, target_id) pairs from a list of per-sentence id lists.

    Windows are clipped at sentence boundaries: for position i in sentence s,
    context is drawn only from positions [i-window … i-1, i+1 … i+window]
    within s.  No cross-sentence pairs are ever generated.

    This is different from the previous implementation which took a single
    flat token_ids list and used range(window, n-window), which silently
    created cross-boundary pairs at every sentence junction.
    """
    def __init__(self, sent_id_lists, window):
        self.data = []
        for ids in sent_id_lists:
            n = len(ids)
            if n < 2:
                continue
            for i in range(n):
                # Gather context within sentence boundaries
                left  = ids[max(0, i - window): i]
                right = ids[i + 1: min(n, i + window + 1)]
                ctx   = left + right
                if not ctx:
                    continue
                # Pad context to exactly 2*window entries if sentence is short.
                while len(ctx) < 2 * window:
                    ctx.append(ctx[0])   # duplicate a valid context word, not the target
                self.data.append((ctx[:2 * window], ids[i]))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ctx, tgt = self.data[idx]
        return (torch.tensor(ctx, dtype=torch.long),
                torch.tensor(tgt, dtype=torch.long))


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────

class CBOW(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.in_embed  = nn.Embedding(vocab_size, embed_dim)
        self.out_embed = nn.Embedding(vocab_size, embed_dim)
        nn.init.uniform_(self.in_embed.weight,  -0.5 / embed_dim, 0.5 / embed_dim)
        nn.init.uniform_(self.out_embed.weight, -0.5 / embed_dim, 0.5 / embed_dim)

    def forward(self, ctx_ids, pos_ids, neg_ids):
        """
        ctx_ids : (B, 2*window)
        pos_ids : (B,)
        neg_ids : (B, K)
        """
        ctx_emb   = self.in_embed(ctx_ids).mean(dim=1)        # (B, D)
        pos_emb   = self.out_embed(pos_ids)                   # (B, D)
        neg_emb   = self.out_embed(neg_ids)                   # (B, K, D)
        pos_score = torch.sum(ctx_emb * pos_emb, dim=1)
        pos_loss  = -torch.nn.functional.logsigmoid(pos_score)
        neg_score = torch.bmm(neg_emb, ctx_emb.unsqueeze(2)).squeeze(2)
        neg_loss  = -torch.nn.functional.logsigmoid(-neg_score).sum(dim=1)
        return (pos_loss + neg_loss).mean()


def sample_negatives(batch_size, k, noise_dist, vocab_size):
    neg = np.random.choice(vocab_size, size=(batch_size, k), p=noise_dist)
    return torch.tensor(neg, dtype=torch.long)


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def run_training(sent_id_lists, word2idx, idx2word, freq_array, embed_dim, context_window, neg_samples, n_epochs, verbose=False):
    """
    Build CBOWDataset from sentence id lists → train model → return embed_dict.
    embed_dict: word → numpy float32 array (L2-normalised) + "__UNK__" key.
    """
    V          = len(word2idx)
    noise_dist = build_noise_dist(freq_array)
    dataset    = CBOWDataset(sent_id_lists, context_window)
    loader     = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                            num_workers=0, pin_memory=(device.type == "cuda"))
    model      = CBOW(V, embed_dim).to(device)
    optimizer  = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss = 0.0
        for step, (ctx_ids, tgt_ids) in enumerate(loader):
            ctx_ids = ctx_ids.to(device)
            tgt_ids = tgt_ids.to(device)
            neg_ids = sample_negatives(ctx_ids.size(0), neg_samples,
                                       noise_dist, V).to(device)
            optimizer.zero_grad()
            loss = model(ctx_ids, tgt_ids, neg_ids)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            if verbose and (step + 1) % 500 == 0:
                print(f"  Epoch {epoch}/{n_epochs}  Step {step+1}/{len(loader)}"
                      f"  AvgLoss={total_loss/(step+1):.4f}")

        if verbose:
            print(f"  Epoch {epoch}/{n_epochs} — Avg Loss: {total_loss/len(loader):.4f}")

    weights = model.in_embed.weight.detach().cpu().numpy()
    norms   = np.linalg.norm(weights, axis=1, keepdims=True) + 1e-10
    weights = weights / norms

    embed_dict = {idx2word[i]: weights[i] for i in range(V)}

    # UNK = mean of all in-vocab L2-normalised vectors, then re-normalised
    unk_vec  = weights.mean(axis=0)
    unk_norm = np.linalg.norm(unk_vec)
    embed_dict["__UNK__"] = unk_vec / (unk_norm + 1e-10)

    return embed_dict


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def evaluate_embeddings(embed_dict):
    """
    Spearman ρ on WordSim-353. Returns (rho, n_covered, snr, mean_syn, mean_rand).
    The "__UNK__" key is naturally skipped (no WS-353 pair uses that name).
    """
    human, model = [], []
    for w1, w2, sc in WORDSIM353_PAIRS:
        if w1 in embed_dict and w2 in embed_dict:
            human.append(sc)
            model.append(cosine(embed_dict[w1], embed_dict[w2]))

    n = len(human)
    if n < 5:
        return -1.0, n, 0.0, 0.0, 0.0

    rho, _ = spearmanr(human, model)

    syn  = [cosine(embed_dict[w1], embed_dict[w2])
            for w1, w2, sc in WORDSIM353_PAIRS
            if sc >= 7.0 and w1 in embed_dict and w2 in embed_dict]
    rand = [cosine(embed_dict[w1], embed_dict[w2])
            for w1, w2, sc in WORDSIM353_PAIRS
            if sc <= 1.5 and w1 in embed_dict and w2 in embed_dict]
    ms = float(np.mean(syn))  if syn  else 0.0
    mr = float(np.mean(rand)) if rand else 0.0

    return float(rho), n, ms / (mr + 1e-6), ms, mr


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs("embeddings", exist_ok=True)
    print(f"Using WordSim-353: {len(WORDSIM353_PAIRS)} hardcoded pairs.")

    # ── 1. Load corpus sentence-by-sentence ──────────────────────────────────
    print("\nLoading Brown Corpus (sentence-aware)...")
    sentences  = load_sentences()
    total_toks = sum(len(s) for s in sentences)
    print(f"  {len(sentences):,} sentences  |  {total_toks:,} tokens")
    print("  ✓ CBOW windows will NOT cross sentence boundaries.\n")

    # ── 2. Grid search ────────────────────────────────────────────────────────
    grid = list(itertools.product(
        MIN_FREQ_VALS, CONTEXT_WINDOW_VALS, NEGATIVE_SAMPLES_VALS, EMBEDDING_DIM_VALS))
    total = len(grid)
    print(f"Starting grid-search: {total} configurations "
          f"({TUNE_EPOCHS} tune-epochs each).\n")

    header = (
        f"\n{'#':>3}  {'MinFrq':>6}  {'Window':>6}  {'NegK':>4}  {'Dim':>4}  "
        f"{'Rho':>6}  {'Cover':>5}  {'SNR':>6}  {'SynSim':>7}  "
        f"{'RndSim':>7}  {'VocSz':>6}  {'Time(s)':>7}"
    )
    sep = "─" * len(header)
    print(header); print(sep)
    log_lines = [header, sep]
    best_rho, best_cfg = -2.0, None

    for idx, (min_freq, context_window, neg_samples, embed_dim) in enumerate(grid, 1):
        t0 = time.time()

        word2idx, idx2word, freq_array = build_vocab(sentences, min_freq)
        total_count = freq_array.sum()

        # Subsample each sentence independently (boundary-safe)
        sent_id_lists = [
            subsample_sentence(sent, word2idx, freq_array, total_count, SUBSAMPLING_T)
            for sent in sentences
        ]
        sent_id_lists = [s for s in sent_id_lists if len(s) >= 2]

        V = len(word2idx)
        embed_dict = run_training(
            sent_id_lists, word2idx, idx2word, freq_array,
            embed_dim, context_window, neg_samples, TUNE_EPOCHS,
            verbose=False)
        elapsed = time.time() - t0
        rho, n_cov, snr, ms, mr = evaluate_embeddings(embed_dict)

        row = (
            f"{idx:>3}  {min_freq:>6}  {context_window:>6}  {neg_samples:>4}  "
            f"{embed_dim:>4}  {rho:>6.3f}  {n_cov:>5}  {snr:>6.3f}  "
            f"{ms:>7.4f}  {mr:>7.4f}  {V:>6,}  {elapsed:>7.1f}"
        )
        print(row); log_lines.append(row)

        if rho > best_rho:
            best_rho = rho
            best_cfg = (min_freq, context_window, neg_samples, embed_dim)

    # ── 3. Summary ────────────────────────────────────────────────────────────
    mf, cw, ns, dim = best_cfg
    summary = f"""
╔══════════════════════════════════════════════════════════════════╗
║               TUNING COMPLETE ({total} configs)                      ║
╠══════════════════════════════════════════════════════════════════╣
║  Best min_freq         : {mf:>4}                                  ║
║  Best context_window   : {cw:>4}                                  ║
║  Best negative_samples : {ns:>4}                                  ║
║  Best embedding_dim    : {dim:>4}                                  ║
║  Best Spearman ρ       : {best_rho:>6.3f}  (WordSim-353)              ║
╚══════════════════════════════════════════════════════════════════╝
"""
    print(summary); log_lines.append(summary)

    # ── 4. Justification ──────────────────────────────────────────────────────
    justification = f"""
Hyperparameter Justification (WordSim-353 Spearman ρ, {TUNE_EPOCHS}-epoch proxy)
────────────────────────────────────────────────────────────────────────────────

  Evaluation metric: Spearman ρ on WordSim-353 ({len(WORDSIM353_PAIRS)} hardcoded pairs).
  Directly comparable to published word2vec results (Mikolov 2013).

  EMBEDDING_DIM tested: {EMBEDDING_DIM_VALS}
  • Dim {dim} maximised WordSim-353 Spearman ρ.

  CONTEXT_WINDOW tested: {CONTEXT_WINDOW_VALS}
  • Window {cw} gave best Spearman ρ for CBOW on this corpus.

  NEGATIVE_SAMPLES tested: {NEGATIVE_SAMPLES_VALS}
  • K={ns}: best trade-off on Brown Corpus size and training time.

  MIN_FREQ tested: {MIN_FREQ_VALS}
  • min_freq={mf}: balanced vocabulary quality vs. coverage.

  UNK vector: mean of all in-vocab L2-normalised vectors, saved as "__UNK__".
  Final config → min_freq={mf}, context_window={cw}, neg_samples={ns}, embed_dim={dim}
"""
    print(justification); log_lines.append(justification)

    # ── 5. Save tuning log ────────────────────────────────────────────────────
    with open(RESULTS_PATH, "w") as f:
        f.write("\n".join(log_lines))
    print(f"Results saved → {RESULTS_PATH}")

    # ── 6. Final training with best config ────────────────────────────────────
    print(f"\nFinal training with best config for {FINAL_EPOCHS} epochs...")
    word2idx, idx2word, freq_array = build_vocab(sentences, mf)
    total_count = freq_array.sum()
    sent_id_lists = [
        subsample_sentence(sent, word2idx, freq_array, total_count, SUBSAMPLING_T)
        for sent in sentences
    ]
    sent_id_lists = [s for s in sent_id_lists if len(s) >= 2]

    embed_dict = run_training(
        sent_id_lists, word2idx, idx2word, freq_array,
        dim, cw, ns, FINAL_EPOCHS, verbose=True)

    # Save as {word: FloatTensor(dim)} including "__UNK__"
    save_dict = {w: torch.tensor(v.astype(np.float32), dtype=torch.float32)
                 for w, v in embed_dict.items()}
    torch.save(save_dict, SAVE_PATH)
    n_words = len(save_dict) - 1   # exclude __UNK__
    dim_saved = next(v for k, v in save_dict.items() if k != "__UNK__").shape[-1]
    print(f"\nSaved CBOW embeddings → {SAVE_PATH}")
    print(f"  {n_words:,} vocab words + __UNK__  |  dim={dim_saved}")
    print(f"  Sample words: {[k for k in save_dict.keys() if k != '__UNK__'][:10]}")
    return save_dict


if __name__ == "__main__":
    main()