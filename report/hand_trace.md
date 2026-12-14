# Hand trace of the Viterbi worked example

Sentence: **ልዩ ዞኑ ያስገነባቸው ፕሮጀክቶች** (w1 to w4, all in the training vocabulary).

To keep the arithmetic manageable, the trace uses four candidate tags: **ADJ, N, VP, VREL**. These contain the best path and its strongest rival at every position. The code searches all 31 tags; the last section shows that both give the same path and the same scores on it. All values are natural logs rounded to 3 decimals.

## 1. Parameters used

**Initial probabilities, log π(t)**

| t | log π(t) |
|---|--:|
| ADJ | -3.407 |
| N | -1.604 |
| VP | -3.906 |
| VREL | -5.406 |

**Transitions, log A(t' → t)** (row = previous tag t', column = current tag t)

| t' \ t | ADJ | N | VP | VREL |
|---|--:|--:|--:|--:|
| ADJ | -2.917 | -0.384 | -3.190 | -3.543 |
| N | -3.170 | -1.141 | -2.183 | -3.075 |
| VP | -2.840 | -1.174 | -2.603 | -3.337 |
| VREL | -2.525 | -0.854 | -3.107 | -4.360 |

**Emissions, log B(t, w)**

| t | ልዩ | ዞኑ | ያስገነባቸው | ፕሮጀክቶች |
|---|--:|--:|--:|--:|
| ADJ | -3.754 | -13.535 | -13.535 | -13.535 |
| N | -8.351 | -9.043 | -15.596 | -5.826 |
| VP | -14.048 | -14.048 | -8.745 | -14.048 |
| VREL | -13.316 | -13.316 | -6.408 | -13.316 |

## 2. Initialisation: V1(t) = log π(t) + log B(t, w1)

| t | log π(t) | log B(t, ልዩ) | V1(t) |
|---|--:|--:|--:|
| ADJ | -3.407 | -3.754 | **-7.161** |
| N | -1.604 | -8.351 | **-9.955** |
| VP | -3.906 | -14.048 | **-17.954** |
| VREL | -5.406 | -13.316 | **-18.722** |

## 3. Recursion, word 2 (ዞኑ): V2(t) = max over t' of [V1(t') + log A(t' → t)] + log B(t, ዞኑ)

| t | from ADJ: V1(ADJ) + log A | from N: V1(N) + log A | from VP: V1(VP) + log A | from VREL: V1(VREL) + log A | best t' | + log B | V2(t) |
|---|--:|--:|--:|--:|---|--:|--:|
| ADJ | -7.161 + (-2.917) = -10.078 | -9.955 + (-3.170) = -13.125 | -17.954 + (-2.840) = -20.794 | -18.722 + (-2.525) = -21.247 | ADJ | -13.535 | **-23.613** |
| N | -7.161 + (-0.384) = -7.545 | -9.955 + (-1.141) = -11.096 | -17.954 + (-1.174) = -19.128 | -18.722 + (-0.854) = -19.576 | ADJ | -9.043 | **-16.588** |
| VP | -7.161 + (-3.190) = -10.351 | -9.955 + (-2.183) = -12.138 | -17.954 + (-2.603) = -20.557 | -18.722 + (-3.107) = -21.829 | ADJ | -14.048 | **-24.399** |
| VREL | -7.161 + (-3.543) = -10.704 | -9.955 + (-3.075) = -13.030 | -17.954 + (-3.337) = -21.291 | -18.722 + (-4.360) = -23.082 | ADJ | -13.316 | **-24.020** |

## 4. Recursion, word 3 (ያስገነባቸው): V3(t) = max over t' of [V2(t') + log A(t' → t)] + log B(t, ያስገነባቸው)

| t | from ADJ: V2(ADJ) + log A | from N: V2(N) + log A | from VP: V2(VP) + log A | from VREL: V2(VREL) + log A | best t' | + log B | V3(t) |
|---|--:|--:|--:|--:|---|--:|--:|
| ADJ | -23.613 + (-2.917) = -26.530 | -16.588 + (-3.170) = -19.758 | -24.399 + (-2.840) = -27.239 | -24.020 + (-2.525) = -26.545 | N | -13.535 | **-33.293** |
| N | -23.613 + (-0.384) = -23.997 | -16.588 + (-1.141) = -17.729 | -24.399 + (-1.174) = -25.573 | -24.020 + (-0.854) = -24.874 | N | -15.596 | **-33.325** |
| VP | -23.613 + (-3.190) = -26.803 | -16.588 + (-2.183) = -18.771 | -24.399 + (-2.603) = -27.002 | -24.020 + (-3.107) = -27.127 | N | -8.745 | **-27.516** |
| VREL | -23.613 + (-3.543) = -27.156 | -16.588 + (-3.075) = -19.663 | -24.399 + (-3.337) = -27.736 | -24.020 + (-4.360) = -28.380 | N | -6.408 | **-26.071** |

## 5. Recursion, word 4 (ፕሮጀክቶች): V4(t) = max over t' of [V3(t') + log A(t' → t)] + log B(t, ፕሮጀክቶች)

| t | from ADJ: V3(ADJ) + log A | from N: V3(N) + log A | from VP: V3(VP) + log A | from VREL: V3(VREL) + log A | best t' | + log B | V4(t) |
|---|--:|--:|--:|--:|---|--:|--:|
| ADJ | -33.293 + (-2.917) = -36.210 | -33.325 + (-3.170) = -36.495 | -27.516 + (-2.840) = -30.356 | -26.071 + (-2.525) = -28.596 | VREL | -13.535 | **-42.131** |
| N | -33.293 + (-0.384) = -33.677 | -33.325 + (-1.141) = -34.466 | -27.516 + (-1.174) = -28.690 | -26.071 + (-0.854) = -26.925 | VREL | -5.826 | **-32.751** |
| VP | -33.293 + (-3.190) = -36.483 | -33.325 + (-2.183) = -35.508 | -27.516 + (-2.603) = -30.119 | -26.071 + (-3.107) = -29.178 | VREL | -14.048 | **-43.226** |
| VREL | -33.293 + (-3.543) = -36.836 | -33.325 + (-3.075) = -36.400 | -27.516 + (-3.337) = -30.853 | -26.071 + (-4.360) = -30.431 | VREL | -13.316 | **-43.747** |

## 6. V matrix

| t | V1 | V2 | V3 | V4 |
|---|--:|--:|--:|--:|
| ADJ | -7.161 | -23.613 | -33.293 | -42.131 |
| N | -9.955 | -16.588 | -33.325 | -32.751 |
| VP | -17.954 | -24.399 | -27.516 | -43.226 |
| VREL | -18.722 | -24.020 | -26.071 | -43.747 |

## 7. Backpointer matrix bp_i(t)

| t | bp2 | bp3 | bp4 |
|---|---|---|---|
| ADJ | ADJ | N | VREL |
| N | ADJ | N | VREL |
| VP | ADJ | N | VREL |
| VREL | ADJ | N | VREL |

## 8. Termination

t4* = argmax V4(t) = **N** (V4 = -32.751).

## 9. Backtracking

- t4* = N
- t3* = bp4(N) = VREL
- t2* = bp3(VREL) = N
- t1* = bp2(N) = ADJ

**Output:** ልዩ/ADJ  ዞኑ/N  ያስገነባቸው/VREL  ፕሮጀክቶች/N

## 10. Comparison with the code (`outputs/viterbi/worked_example.txt`, all 31 tags)

| Cell | Hand trace | Code | Match |
|---|--:|--:|---|
| V1(ADJ) | -7.161 | -7.161 | yes |
| V2(N) | -16.588 | -16.588 | yes |
| V3(VREL) | -26.071 | -26.071 | yes |
| V4(N) | -32.751 | -32.751 | yes |
| V3(VP) | -27.516 | -27.516 | yes |

Path, hand trace: ADJ N VREL N. Path, code: ADJ N VREL N. Identical.

Small differences in the last decimal come from rounding each log value to 3 decimals by hand. Restricting the hand trace to four tags does not change the result because every best predecessor on the path (ADJ, N, VREL) is among them.
