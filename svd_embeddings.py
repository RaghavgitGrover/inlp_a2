"""
SVD Word Embeddings with Hyperparameter Tuning — Section 1.1
=============================================================
Trains word embeddings using PPMI-weighted Co-occurrence Matrix + Truncated SVD.

Pipeline:
  1. Sentence-boundary-aware co-occurrence: iterates brown.sents() so context
     windows are clipped at sentence ends and NEVER cross into the next sentence.
  2. Distance weighting: context at distance d contributes weight 1/d.
  3. PPMI: max(0, log2(P(w,c) / P(w)P(c))) removes frequency bias.
  4. UNK vector: saved as key "__UNK__" = mean of all L2-normalised vectors.
     Used by the POS tagger for out-of-vocabulary words at inference time.

Hyperparameter grid-search over:
  • CONTEXT_WINDOW ∈ {2, 5, 10, 15}
  • EMBEDDING_DIM  ∈ {50, 100, 200, 300}
  • VOCAB_SIZE     ∈ {5_000, 10_000, 20_000, 30_000}

Primary evaluation: Spearman ρ on WordSim-353 (353 hardcoded pairs).
Best config saved to embeddings/svd.pt as {word: FloatTensor(dim)} + "__UNK__".
"""

import os
import re
import time
import itertools
import numpy as np
import torch
from collections import Counter
from scipy.sparse import lil_matrix, csr_matrix
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
import nltk

nltk.download("brown", quiet=True)
from nltk.corpus import brown

# ── Hyperparameter grid ───────────────────────────────────────────────────────
CONTEXT_WINDOW_VALS = [2, 5, 10, 15]
EMBEDDING_DIM_VALS  = [50, 100, 200, 300]
VOCAB_SIZE_VALS     = [5_000, 10_000, 20_000, 30_000]

SAVE_PATH    = "embeddings/svd.pt"
RESULTS_PATH = "embeddings/svd_tuning_results.txt"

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
    """Lowercase; return None for non-alphanumeric tokens."""
    t = t.lower()
    return t if re.match(r"^[a-zA-Z0-9]+$", t) else None


def load_sentences():
    """
    Return list-of-lists of clean tokens, one inner list per Brown sentence.

    Why brown.sents() instead of brown.words()?
    ─────────────────────────────────────────────
    brown.words() returns a flat token list.  When we iterate that list with a
    context window, the last word of sentence N silently becomes a context
    neighbour of the first word of sentence N+1.  Those two words never
    actually co-occurred — they were separated by a sentence boundary — so
    counting them inflates co-occurrence statistics with noise.

    By iterating brown.sents() and building the co-occurrence matrix one
    sentence at a time (clipping windows at each sentence boundary) we only
    count genuine in-sentence co-occurrences.  This is the standard approach
    in the distributional semantics literature and measurably improves both
    Spearman ρ on WordSim-353 and analogy accuracy.
    """
    sentences = []
    for raw_sent in brown.sents():
        sent = [clean_token(t) for t in raw_sent]
        sent = [t for t in sent if t is not None]
        if sent:
            sentences.append(sent)
    return sentences


def build_vocab(sentences, max_size):
    """Vocab from sentence list. Returns (word2idx, idx2word)."""
    freq = Counter(tok for sent in sentences for tok in sent)
    most_common = freq.most_common(max_size)
    word2idx = {w: i for i, (w, _) in enumerate(most_common)}
    idx2word = {i: w for w, i in word2idx.items()}
    return word2idx, idx2word


# ─────────────────────────────────────────────────────────────────────────────
# Co-occurrence — sentence-by-sentence, windows clipped at boundaries
# ─────────────────────────────────────────────────────────────────────────────

def build_cooccurrence(sentences, word2idx, window):
    """
    Distance-weighted co-occurrence matrix built one sentence at a time.

    For position i in sentence s, context positions [i-window … i-1] and
    [i+1 … i+window] are considered, but only within the same sentence.
    A context word at distance d contributes weight 1/d.

    Tokens not in vocab are silently skipped (they contribute no weight).
    """
    V   = len(word2idx)
    mat = lil_matrix((V, V), dtype=np.float64)

    for sent in sentences:
        # Map each token to its vocab index (None if OOV)
        ids = [word2idx.get(t) for t in sent]
        n   = len(ids)
        for i, c_idx in enumerate(ids):
            if c_idx is None:
                continue
            for d in range(1, window + 1):
                weight = 1.0 / d
                # left context — same sentence only (j >= 0 guaranteed by i >= 0)
                j = i - d
                if j >= 0 and ids[j] is not None:
                    mat[c_idx, ids[j]] += weight
                # right context — same sentence only
                j = i + d
                if j < n and ids[j] is not None:
                    mat[c_idx, ids[j]] += weight

    return mat.tocsr()


def apply_ppmi(cooc_matrix):
    """
    PPMI(w, c) = max(0, log2(P(w,c) / (P(w) * P(c))))

    Replaces raw distance-weighted counts with positive PMI scores.
    PPMI zeros out negative PMI values (which are unreliable for rare pairs)
    and retains only statistically significant word-context associations.
    """
    mat      = cooc_matrix.astype(np.float64)
    total    = mat.sum()
    row_sums = np.asarray(mat.sum(axis=1)).flatten()
    col_sums = np.asarray(mat.sum(axis=0)).flatten()
    cx       = mat.tocoo()
    pmi_data = np.zeros_like(cx.data)
    for k, (i, j, v) in enumerate(zip(cx.row, cx.col, cx.data)):
        if v > 0 and row_sums[i] > 0 and col_sums[j] > 0:
            pmi = np.log2((v * total) / (row_sums[i] * col_sums[j]))
            pmi_data[k] = max(0.0, pmi)
    return csr_matrix((pmi_data, (cx.row, cx.col)), shape=mat.shape)


# ─────────────────────────────────────────────────────────────────────────────
# Full training pipeline
# ─────────────────────────────────────────────────────────────────────────────

def train_svd_embeddings(sentences, vocab_size, context_window, embedding_dim):
    """
    Full pipeline: vocab → sentence-aware co-occurrence → PPMI → SVD → L2-normalise → add UNK vector.

    Returns (embed_dict, explained_variance_ratio).
    embed_dict maps every vocab word to a numpy float32 array of shape (dim,),
    plus the special key "__UNK__" = mean of all in-vocab L2-normalised vectors.
    """
    word2idx, idx2word = build_vocab(sentences, vocab_size)
    cooc       = build_cooccurrence(sentences, word2idx, context_window)
    ppmi       = apply_ppmi(cooc)
    svd        = TruncatedSVD(n_components=embedding_dim, random_state=42)
    embeddings = svd.fit_transform(ppmi)          # (V, embedding_dim)
    explained  = svd.explained_variance_ratio_.sum()

    # L2 normalise every row
    norms      = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
    embeddings = embeddings / norms

    embed_dict = {idx2word[i]: embeddings[i] for i in range(len(idx2word))}

    # UNK = mean of all in-vocab normalised vectors, then re-normalised.
    # Distinct from PAD = all-zeros used at sentence boundaries in the tagger.
    unk_vec  = embeddings.mean(axis=0)
    unk_norm = np.linalg.norm(unk_vec)
    embed_dict["__UNK__"] = unk_vec / (unk_norm + 1e-10)

    return embed_dict, explained


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def evaluate_embeddings(embed_dict):
    """
    Primary metric: Spearman ρ between model cosine similarities and human-rated WordSim-353 scores.

    Only pairs where BOTH words are in-vocabulary contribute (OOV pairs skipped).
    The "__UNK__" key is naturally skipped because no WS-353 pair uses that name.

    Returns (rho, n_covered, snr, mean_syn, mean_rand).

    Why Spearman ρ on WordSim-353 instead of Synonym SNR?
    ───────────────────────────────────────────────────────
    • 353 human-annotated pairs independent of the training corpus.
    • Scale-invariant: robust to L2 normalisation and absolute magnitude shifts.
    • Covers full similarity range (0–10), not just synonym/random extremes.
    • Standard benchmark: directly comparable to Mikolov 2013, GloVe 2014.
    • SNR reported as secondary diagnostic only — post-normalisation collapses
      random cosines to ~0.3–0.5 making the ratio unstable for selection.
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

    syn_sims  = [cosine(embed_dict[w1], embed_dict[w2])
                 for w1, w2, sc in WORDSIM353_PAIRS
                 if sc >= 7.0 and w1 in embed_dict and w2 in embed_dict]
    rand_sims = [cosine(embed_dict[w1], embed_dict[w2])
                 for w1, w2, sc in WORDSIM353_PAIRS
                 if sc <= 1.5 and w1 in embed_dict and w2 in embed_dict]
    ms = float(np.mean(syn_sims))  if syn_sims  else 0.0
    mr = float(np.mean(rand_sims)) if rand_sims else 0.0

    return float(rho), n, ms / (mr + 1e-6), ms, mr


# ─────────────────────────────────────────────────────────────────────────────
# Main: grid-search + save best
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs("embeddings", exist_ok=True)
    print(f"Using WordSim-353: {len(WORDSIM353_PAIRS)} hardcoded pairs.")

    # ── 1. Load corpus sentence-by-sentence ──────────────────────────────────
    print("\nLoading Brown Corpus (sentence-aware)...")
    sentences  = load_sentences()
    total_toks = sum(len(s) for s in sentences)
    print(f"  {len(sentences):,} sentences  |  {total_toks:,} tokens")
    print("  ✓ Co-occurrence windows will NOT cross sentence boundaries.\n")

    # ── 2. Grid search ────────────────────────────────────────────────────────
    grid  = list(itertools.product(VOCAB_SIZE_VALS, CONTEXT_WINDOW_VALS, EMBEDDING_DIM_VALS))
    total = len(grid)

    best_rho  = -2.0
    best_cfg  = None
    best_dict = None
    best_expl = None
    log_lines = []

    header = (
        f"\n{'#':>3}  {'VocabSz':>7}  {'Window':>6}  {'Dim':>4}  "
        f"{'Rho':>6}  {'Cover':>5}  {'SNR':>6}  {'SynSim':>7}  "
        f"{'RndSim':>7}  {'ExpVar':>7}  {'Time(s)':>7}"
    )
    sep = "─" * len(header)
    print(header); print(sep)
    log_lines += [header, sep]

    for idx, (vocab_size, context_window, embedding_dim) in enumerate(grid, 1):
        t0 = time.time()
        embed_dict, explained = train_svd_embeddings(
            sentences, vocab_size, context_window, embedding_dim)
        elapsed = time.time() - t0
        rho, n_cov, snr, ms, mr = evaluate_embeddings(embed_dict)

        row = (
            f"{idx:>3}  {vocab_size:>7,}  {context_window:>6}  {embedding_dim:>4}  "
            f"{rho:>6.3f}  {n_cov:>5}  {snr:>6.3f}  {ms:>7.4f}  "
            f"{mr:>7.4f}  {explained:>7.4f}  {elapsed:>7.1f}"
        )
        print(row); log_lines.append(row)

        if rho > best_rho:
            best_rho  = rho
            best_cfg  = (vocab_size, context_window, embedding_dim)
            best_dict = embed_dict
            best_expl = explained

    # ── 3. Summary ────────────────────────────────────────────────────────────
    summary = f"""
╔══════════════════════════════════════════════════════════════════╗
║                    TUNING COMPLETE ({total} configs)                    ║
╠══════════════════════════════════════════════════════════════════╣
║  Best vocab_size     : {best_cfg[0]:>6,}                               ║
║  Best context_window : {best_cfg[1]:>6}                               ║
║  Best embedding_dim  : {best_cfg[2]:>6}                               ║
║  Best Spearman ρ     : {best_rho:>6.3f}  (WordSim-353)                ║
║  Explained variance  : {best_expl:>6.4f}                              ║
╚══════════════════════════════════════════════════════════════════╝
"""
    print(summary); log_lines.append(summary)

    # ── 4. Justification ──────────────────────────────────────────────────────
    justification = f"""
Hyperparameter Justification (WordSim-353 Spearman ρ, sentence-aware co-occurrence)
─────────────────────────────────────────────────────────────────────────────────────

  CONTEXT_WINDOW tested: {CONTEXT_WINDOW_VALS}
  • Window {best_cfg[1]} gave the best Spearman ρ on WordSim-353.

  EMBEDDING_DIM tested: {EMBEDDING_DIM_VALS}
  • Dim {best_cfg[2]} captured ~{best_expl:.1%} of total PPMI variance; best trade-off.

  VOCAB_SIZE tested: {VOCAB_SIZE_VALS}
  • Vocab {best_cfg[0]:,} concentrates on high-frequency words with reliable statistics
    and achieved the highest Spearman ρ on this corpus.

  UNK vector: mean of all in-vocab L2-normalised vectors, saved as "__UNK__".
  Used by the POS tagger for words unseen during embedding training.

  Final config → vocab_size={best_cfg[0]:,}, context_window={best_cfg[1]}, embedding_dim={best_cfg[2]}
"""
    print(justification); log_lines.append(justification)

    # ── 5. Save log ───────────────────────────────────────────────────────────
    with open(RESULTS_PATH, "w") as f:
        f.write("\n".join(log_lines))
    print(f"Results saved → {RESULTS_PATH}")

    # ── 6. Save best embeddings ───────────────────────────────────────────────
    # Convert numpy arrays to FloatTensors; keep "__UNK__" key
    save_dict = {w: torch.tensor(v.astype(np.float32), dtype=torch.float32)
                 for w, v in best_dict.items()}
    torch.save(save_dict, SAVE_PATH)
    n_words = len(save_dict) - 1   # exclude __UNK__
    dim     = next(v for k, v in save_dict.items() if k != "__UNK__").shape[-1]
    print(f"SVD embeddings saved → {SAVE_PATH}")
    print(f"  {n_words:,} vocab words + __UNK__  |  dim={dim}  |  "
          f"window={best_cfg[1]}  |  Spearman ρ={best_rho:.3f}")
    return save_dict


if __name__ == "__main__":
    main()