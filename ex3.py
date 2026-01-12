# Student Eyal Seckbach 324863539
import re

import numpy as np
import matplotlib.pyplot as plt
from collections import Counter, defaultdict

# --- Constants & Configuration ---
INPUT_FILE = "develop.txt"
TOPICS_FILE = "topics.txt"
NUM_CLUSTERS = 9  # Fixed number of clusters
LAMBDA_VAL = 0.1  # Smoothing parameter (tunable)
EPSILON = 1e-4  # Convergence threshold
MIN_ITERS = 3  # Minimum iterations before checking convergence


def parse_text_words(file_path: str) -> np.ndarray:
    # regex: match '<TRAIN' whitespace digits ... '>'    (case-insensitive)
    header_re = re.compile(r'<TRAIN\s+(\d+)[^>]*>', re.IGNORECASE)
    with open(file_path, "r", encoding="utf-8") as fh:
        text = fh.read()

    matches = list(header_re.finditer(text))
    words = []
    all_words = Counter()

    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        block = text[start:end].strip()
        all_words.update(block.split())

    # filter all_words to contain only words that occur more than 3 times
    filtered_words = {word for word, count in all_words.items() if count > 3}
    docs = np.zeros((len(matches), len(filtered_words)), dtype=np.int8)
    word_to_idx = {word: idx for idx, word in enumerate(sorted(filtered_words))}

    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        block = text[start:end].strip()
        for word in block.split():
            if word in filtered_words:
                j = word_to_idx[word]
                docs[i][j] += 1
    return docs


def initialize_parameters(docs, N, V, k=NUM_CLUSTERS):
    # Create Soft Assignments Matrix (N x k)
    # w_ij[i][j] is 1 if i % k == j else 0
    w_ij_init = np.zeros((N, k))

    for i in range(N):
        w_ij_init[i, i % k] = 1

    # Run one M-step to compute initial alpha and P_w_c from these hard assignments
    docs, log_alpha, log_P_w_c = m_step(docs, w_ij_init, k, V)

    return log_alpha, log_P_w_c


def e_step(ntk, log_alpha, log_pik):
    """
    Performs the Expectation step to calculate soft assignments P(C|d).
    :param ntk: numpy 2D array of shape (N, V) where docs[i][w] is the count of word w in document i
    :param log_alpha: numpy 1D array of shape (k,)
    :param log_pik: numpy 2D array of shape (k, V)
    :return w_ij: numpy 2D array of shape (N, k) where w_ij[i][j] is the soft assignment of doc i to cluster j
    """

    # ntk: (N, V), log_pik.T: (V, k) -> Result: (N, k)
    log_likelihood_data = np.dot(ntk, log_pik.T)

    # Add log_alpha (k,) to every row of log_likelihood_data (N, k)
    zi = log_likelihood_data + log_alpha

    K = 10
    m_t = np.max(zi, axis=1, keepdims=True)

    # Calculate shifted exponential
    shifted = zi - m_t
    shifted_exp = np.exp(shifted)

    # Calculate denominator
    dom = np.sum(shifted_exp * (shifted >= -K), axis=1)

    # Calculate w_ij, handling underflow
    wti = np.where(shifted < -K, 0, shifted_exp / dom)
    return wti


def m_step(ntk, wti, k=NUM_CLUSTERS, lam=LAMBDA_VAL):
    """
    Performs the Maximization step to update parameters alpha and P(w|C).
    :param ntk: numpy 2D array of shape (N, V) where docs[i][w] is the count of word w in document i
    :param wti: numpy 2D array of shape (N, k) where w_ij[i][j] is the soft assignment of doc i to cluster j
    :param k: Number of clusters
    :param lam: Smoothing parameter
    :return log_alpha, log_P_w_c
    """
    N, V = ntk.shape


    alpha = np.sum(wti, axis=0) / N

    # implement the second solution proposed in the underflow pdf
    mask = alpha != 0

    alpha = alpha[mask]

    alpha /= alpha.sum()
    log_alpha = np.log(alpha)

    # --- 2. Update P(w | C) (Word Probabilities) ---
    # We need the weighted sum of every word for every cluster.
    # docs is (N, V), w_ij is (N, k).
    # We want a matrix (k, V) where element (j, t) is sum_i(w_ij * doc_it).
    # This is a matrix multiplication: w_ij.T @ docs

    weighted_word_counts = np.dot(wti.T, ntk)  # Shape: (k, V)

    # Apply Lidstone Smoothing
    numerator = np.dot(wti.T, ntk) + lam

    # Calculate Denominator
    nt = np.sum(ntk, axis=1, keepdims=True)  # Shape: (N, 1)
    # TODO: fix the exises
    dom  = np.dot(w_ij.T, nt)  # TODO: fix the exises
    denominator = np.sum(numerator, axis=1, keepdims=True)

    # P(w | C) = Numerator / Denominator
    pik = numerator / denominator

    # Convert to log space
    log_P_w_c = np.log(pik)

    return ntk, log_alpha, log_P_w_c


def compute_likelihood(docs, log_alpha, log_P_w_c):
    """
    Computes total log-likelihood: Sum_i log(Sum_j P(d_i, C_j))
    """
    total_ll = 0.0
    # Use the same log-sum-exp logic as E-step to get the per-doc likelihood
    return total_ll


def compute_perplexity(ll, total_words):
    """
    Perplexity = exp(-1/N * LogLikelihood)
    """
    return np.exp(-1.0 / total_words * ll)


def evaluate_model(docs, log_alpha, log_P_w_c, topics_file):
    """
    Performs final evaluation:
    1. Hard assignment (argmax).
    2. Confusion Matrix (sorted by cluster size).
    3. Accuracy calculation.
    """
    print("\n--- Evaluation ---")

    # 1. Get Hard Assignments
    # w_ij = e_step(...)
    # clusters = np.argmax(w_ij, axis=1)

    # 2. Load Topics (topics.txt)
    # Map article_id -> list of topics

    # 3. Build Confusion Matrix
    # Matrix M of size 9x9.
    # Rows = Clusters, Cols = Topics (fixed order from file).
    # Sort rows by cluster size (descending).

    # 4. Calculate Accuracy
    # For each cluster, identify the "Dominant Topic".
    # An assignment is correct if the article's true topics include the cluster's dominant topic.
    # Accuracy = Correct / Total

    print("Accuracy: ...")
    # TODO: Print confusion matrix and accuracy


def main():
    # 1. Preprocess
    docs = parse_text_words(INPUT_FILE)
    N = docs.shape[0]
    V = docs.shape[1]

    # 2. Initialize
    log_alpha, log_P_w_c = initialize_parameters(docs, N, V)

    # 3. EM Training Loop
    ll_history = []
    perp_history = []
    iteration = 0

    while True:
        iteration += 1
        print(f"Iteration {iteration}...")

        # E-Step
        w_ij = e_step(docs, log_alpha, log_P_w_c)

        # M-Step
        docs, log_alpha, log_P_w_c = m_step(docs, w_ij, NUM_CLUSTERS, V)

        # Metrics
        ll = compute_likelihood(docs, log_alpha, log_P_w_c)
        perp = compute_perplexity(ll, total_words)

        ll_history.append(ll)
        perp_history.append(perp)
        print(f"  LL: {ll:.4f}, Perplexity: {perp:.4f}")

        # Check Convergence
        if iteration >= MIN_ITERS:
            diff = ll - ll_history[-2]
            if 0 <= diff < EPSILON:
                print("Converged.")
                break
            elif diff < 0:
                print("Warning: Likelihood decreased (check numerical stability).")

    # 4. Final Evaluation
    evaluate_model(docs, log_alpha, log_P_w_c, TOPICS_FILE)

    # TODO: Plot ll_history and perp_history using matplotlib


if __name__ == "__main__":
    main()
