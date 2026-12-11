"""Check Viterbi against brute-force search on small random HMMs."""
import itertools

import numpy as np

from viterbi import viterbi


def path_score(path, obs, log_pi, log_A, log_B):
    """Joint log probability of one tag sequence with the words."""
    score = log_pi[path[0]] + log_B[path[0], obs[0]]
    for i in range(1, len(obs)):
        score += log_A[path[i - 1], path[i]] + log_B[path[i], obs[i]]
    return score


def brute_force(obs, log_pi, log_A, log_B):
    """Score every possible tag sequence and return the best one."""
    best_path, best_score = None, -np.inf
    for path in itertools.product(range(len(log_pi)), repeat=len(obs)):
        score = path_score(path, obs, log_pi, log_A, log_B)
        if score > best_score:
            best_path, best_score = list(path), score
    return best_path, best_score


def main():
    rng = np.random.default_rng(0)
    trials = 300
    for trial in range(trials):
        num_tags, num_words = int(rng.integers(2, 5)), int(rng.integers(2, 6))
        pi = rng.dirichlet(np.ones(num_tags))
        A = rng.dirichlet(np.ones(num_tags), size=num_tags)
        B = rng.dirichlet(np.ones(num_words), size=num_tags)
        obs = list(rng.integers(0, num_words, size=int(rng.integers(1, 7))))
        path, score, _, _ = viterbi(obs, np.log(pi), np.log(A), np.log(B))
        expected_path, expected_score = brute_force(obs, np.log(pi), np.log(A), np.log(B))
        # Two different paths can tie exactly, so compare scores, not paths.
        assert abs(score - expected_score) < 1e-9, (trial, score, expected_score)
        assert abs(path_score(path, obs, np.log(pi), np.log(A), np.log(B)) - score) < 1e-9
    print(f"OK: Viterbi found the best score on {trials} random models.")


if __name__ == "__main__":
    main()