# Copyright (c) 2022 - 2026 Jakub Więckowski

import numpy as np
import pytest
from pyfdm.methods import *
from pyfdm.utils import (
    minmax_normalization, sqrt_normalization, sum_normalization, max_normalization, linear_normalization,
    waspas_normalization, cocoso_normalization, saw_normalization, vector_normalization,
)
from pyfdm.utils import euclidean_distance, hamming_distance


def test_fARAS():
    """
        Test verifying correctness of the fuzzy ARAS method combined with Triangular Fuzzy Number
        Reference value: Fu, Y. K., Wu, C. J., & Liao, C. N. (2021). Selection of in-flight duty-free product suppliers using a combination fuzzy AHP, fuzzy ARAS, and MSGP methods. Mathematical Problems in Engineering, 2021.

        Decision matrix from Table 7, fuzzy weights from Table 5, all criteria are benefit criteria. Table 7/8 print
        S2/c4 as (0.4, 0.59, 0.98) and S3/c4 as (0.3, 0.34, 0.9); the column totals of Table 8 and Table 9 match
        (0.4, 0.59, 0.9) and (0.3, 0.54, 0.9), so these values are used. The extended matrix is compared with
        Table 8 (S0 = 1), the weighted normalized matrix with Table 10 and S and Q with the last rows of Table 10.
        Four cells of Table 10 do not equal Table 9 times the weights and are corrected here: S0/c3 l printed 0
        (0.18 * 0.5 = 0.09), S0/c1 m printed 0.19 (0.251 * 0.71 = 0.18), S1/c3 m printed 0.10 (0.153 * 0.73 = 0.11)
        and S3/c1 m printed 0.10 (0.131 * 0.71 = 0.09). Table 10 computes S from the rounded fuzzy sums, hence S
        agrees to 0.003.
    """

    matrix = np.array([
        [[0.3, 0.54, 1], [0.3, 0.58, 0.9], [0.4, 0.63, 0.9],
            [0.3, 0.49, 0.8], [0.4, 0.67, 1]],
        [[0.3, 0.56, 0.9], [0.3, 0.49, 0.8], [0.4, 0.63, 0.8],
            [0.4, 0.59, 0.9], [0.4, 0.59, 0.9]],
        [[0.3, 0.52, 0.8], [0.5, 0.7, 1], [0.3, 0.54, 0.9],
            [0.3, 0.54, 0.9], [0.4, 0.59, 0.9]],
        [[0.4, 0.59, 0.9], [0.4, 0.64, 1], [0.3, 0.73, 1],
            [0.4, 0.63, 0.9], [0.3, 0.58, 1]],
        [[0.5, 0.77, 1], [0.4, 0.63, 0.9], [0.3, 0.6, 0.9],
            [0.4, 0.64, 1], [0.4, 0.63, 1]],
    ])

    weights = np.array([[0.4, 0.71, 1], [0.4, 0.61, 0.9], [
        0.5, 0.73, 1], [0.3, 0.52, 0.9], [0.2, 0.63, 1]])
    types = np.array([1, 1, 1, 1, 1])

    f_aras = fARAS()

    calculated_result = f_aras(matrix, weights, types)
    steps = f_aras.intermediate_results

    np.testing.assert_allclose(
        steps['Extended matrix (with optimal row)']['data'][0], np.ones((5, 3)))

    # Table 10: rows are criteria, columns are S0..S5
    table_10 = np.array([
        [(0.07, 0.18, 0.36), (0.02, 0.10, 0.36), (0.02, 0.10, 0.32), (0.02, 0.09, 0.29), (0.03, 0.11, 0.32), (0.04, 0.14, 0.36)],
        [(0.07, 0.15, 0.31), (0.02, 0.09, 0.28), (0.02, 0.07, 0.25), (0.04, 0.11, 0.31), (0.03, 0.10, 0.31), (0.03, 0.09, 0.28)],
        [(0.09, 0.18, 0.37), (0.04, 0.11, 0.33), (0.04, 0.11, 0.30), (0.03, 0.10, 0.33), (0.03, 0.13, 0.37), (0.03, 0.11, 0.33)],
        [(0.05, 0.13, 0.32), (0.02, 0.07, 0.26), (0.02, 0.08, 0.29), (0.02, 0.07, 0.29), (0.02, 0.08, 0.29), (0.02, 0.09, 0.32)],
        [(0.03, 0.15, 0.34), (0.01, 0.10, 0.34), (0.01, 0.09, 0.31), (0.01, 0.09, 0.31), (0.01, 0.09, 0.34), (0.01, 0.10, 0.34)],
    ]).transpose(1, 0, 2)
    np.testing.assert_allclose(
        steps['Weighted normalized matrix']['data'], table_10, atol=0.006)

    np.testing.assert_allclose(
        steps['Overall utility (S)']['data'],
        [0.943, 0.717, 0.680, 0.702, 0.754, 0.763], atol=0.003)
    np.testing.assert_allclose(
        calculated_result, [0.76, 0.72, 0.74, 0.80, 0.81], atol=0.005)
    assert (f_aras.rank() == [3, 5, 4, 2, 1]).all()


def test_fARAS_cost_optimal_row():
    """
        For cost criteria the optimal alternative takes the smallest value (Fu et al. 2021, Eq. (3)) and the
        normalized values stay TFNs, so turning a cost criterion into its reciprocal benefit counterpart keeps the
        ranking of a dominated alternative last.
    """
    matrix = np.array([
        [[2, 3, 4], [5, 6, 7]],
        [[3, 4, 5], [4, 5, 6]],
        [[4, 5, 6], [3, 4, 5]],
    ], dtype=float)
    weights = np.array([[0.4, 0.5, 0.6], [0.4, 0.5, 0.6]])
    types = np.array([1, -1])

    f_aras = fARAS()
    f_aras(matrix, weights, types)
    steps = f_aras.intermediate_results
    np.testing.assert_allclose(
        steps['Extended matrix (with optimal row)']['data'][0],
        [[6, 6, 6], [3, 3, 3]])
    normalized = np.asarray(steps['Normalized matrix']['data'], dtype=float)
    assert (np.diff(normalized, axis=2) >= 0).all()
    assert f_aras.rank()[0] == 3


def test_fAROMAN():
    """
        Test verifying correctness of the fuzzy AROMAN method combined with Triangular Fuzzy Number
        Reference value: Gottwald, D., Chocholáč, J., Kayacı Çodur, M., Čubranić-Dobrodolac, M., & Yazir, K. (2024). Z-Numbers-Based MCDM Approach for Personnel Selection at Institutions of Higher Education for Transportation. Mathematics, 12(4), 523.

        Z-numbers fuzzy decision matrix from Table 7 (C1 is the only cost criterion), weights from Table 11, beta = 0.5.
        The steps are compared with Tables 8-10, 13 and 14 and the final scores with Table 15, all published with two
        decimals. Table 15 gives the means of the fuzzy scores R.
    """

    matrix = np.array([
        [[4.06, 5.02, 5.95], [1.63, 2.12, 2.55], [1.00, 1.00, 1.87], [1.76, 2.40, 2.98], [1.91, 2.72, 3.48]],
        [[4.19, 4.88, 5.54], [2.40, 2.98, 3.51], [2.07, 3.09, 4.06], [1.87, 2.18, 2.45], [1.86, 2.05, 2.21]],
        [[4.47, 4.47, 5.01], [1.91, 2.72, 3.48], [1.00, 1.00, 1.62], [3.09, 4.06, 5.02], [2.12, 2.55, 2.93]],
        [[2.55, 2.93, 3.28], [2.98, 3.51, 4.00], [1.00, 2.07, 3.09], [2.98, 3.51, 4.00], [2.40, 2.98, 3.51]],
    ])
    weights = np.array([0.10, 0.20, 0.30, 0.25, 0.15])
    types = np.array([-1, 1, 1, 1, 1])

    f_aroman = fAROMAN()
    calculated_result = f_aroman(matrix, weights, types)
    steps = f_aroman.intermediate_results

    table_8 = np.array([
        [[0.45, 0.73, 1.00], [0.00, 0.21, 0.39], [0.00, 0.00, 0.28], [0.00, 0.20, 0.37], [0.03, 0.52, 0.98]],
        [[0.48, 0.69, 0.88], [0.33, 0.57, 0.79], [0.35, 0.68, 1.00], [0.03, 0.13, 0.21], [0.00, 0.11, 0.21]],
        [[0.57, 0.57, 0.72], [0.12, 0.46, 0.78], [0.00, 0.00, 0.20], [0.41, 0.71, 1.00], [0.16, 0.42, 0.65]],
        [[0.00, 0.11, 0.22], [0.57, 0.79, 1.00], [0.00, 0.35, 0.68], [0.37, 0.54, 0.69], [0.33, 0.68, 1.00]],
    ])
    table_9 = np.array([
        [[0.40, 0.57, 0.76], [0.24, 0.37, 0.56], [0.18, 0.25, 0.69], [0.24, 0.38, 0.60], [0.31, 0.52, 0.83]],
        [[0.42, 0.55, 0.71], [0.35, 0.52, 0.77], [0.37, 0.78, 1.50], [0.25, 0.35, 0.49], [0.30, 0.39, 0.53]],
        [[0.44, 0.51, 0.64], [0.28, 0.47, 0.76], [0.18, 0.25, 0.60], [0.41, 0.65, 1.00], [0.34, 0.49, 0.70]],
        [[0.25, 0.33, 0.42], [0.43, 0.61, 0.87], [0.18, 0.52, 1.14], [0.40, 0.56, 0.80], [0.39, 0.57, 0.84]],
    ])
    table_10 = np.array([
        [[0.21, 0.32, 0.44], [0.06, 0.14, 0.24], [0.04, 0.06, 0.24], [0.06, 0.14, 0.24], [0.09, 0.26, 0.45]],
        [[0.22, 0.31, 0.40], [0.17, 0.27, 0.39], [0.18, 0.36, 0.63], [0.07, 0.12, 0.18], [0.08, 0.13, 0.18]],
        [[0.25, 0.27, 0.34], [0.10, 0.23, 0.38], [0.04, 0.06, 0.20], [0.20, 0.34, 0.50], [0.13, 0.23, 0.34]],
        [[0.06, 0.11, 0.16], [0.25, 0.35, 0.47], [0.04, 0.22, 0.46], [0.19, 0.27, 0.37], [0.18, 0.31, 0.46]],
    ])
    table_14_L = np.array([[0.68, 0.71, 0.73], [0.68, 0.71, 0.72], [0.68, 0.70, 0.71], [0.60, 0.64, 0.66]])
    table_14_A = np.array([[0.07, 0.15, 0.29], [0.14, 0.25, 0.38], [0.13, 0.22, 0.35], [0.17, 0.29, 0.43]])
    table_15 = np.array([0.59, 0.64, 0.63, 0.72])

    np.testing.assert_allclose(steps['Min-max normalized matrix']['data'], table_8, atol=0.006)
    # Normalization No. 2 divides each TFN by the fuzzy norm of its criterion, e.g. 4.06 / N_u = 0.40 for A1, C1
    np.testing.assert_allclose(steps['Vector normalized matrix']['data'], table_9, atol=0.006)
    # Eq. (9): the aggregated normalization is divided by 2, e.g. (0.5 * 0.45 + 0.5 * 0.40) / 2 = 0.21 for A1, C1
    np.testing.assert_allclose(steps['Aggregated normalized matrix']['data'], table_10, atol=0.006)
    np.testing.assert_allclose(steps['Lambda (λ)']['data'], [0.10])
    # The lower bound of L for A3 is 0.68 in Table 14, while (0.0252)^0.1 = 0.692 follows from Table 13
    np.testing.assert_allclose(steps['Cost utility (L)']['data'], table_14_L, atol=0.015)
    np.testing.assert_allclose(steps['Benefit utility (A)']['data'], table_14_A, atol=0.006)
    np.testing.assert_allclose(np.mean(calculated_result, axis=1), table_15, atol=0.005)
    # A4 is the best candidate, followed by A2, A3 and A1
    assert (f_aroman.rank() == [4, 2, 3, 1]).all()

def test_fAROMAN_drivers_selection():
    """
        Reference value: Čubranić-Dobrodolac, M., Jovčić, S., Bošković, S., & Babić, D. (2023). A decision-making model for professional drivers selection: A hybridized fuzzy-AROMAN-Fuller approach. Mathematics, 11(13), 2831.

        Decision matrix from Table 11 (criteria C4, C8, C3, C1, C9, C5, C6; C3 and C9 are cost criteria), weights of the
        Fuller method normalized to sum to one. Tables 14-17 of the paper are computed without the division by 2 of its
        own Eq. (26), so only the steps before the aggregation and the ranking are compared: normalization No. 1
        (Table 12), normalization No. 2 (Table 13, where the lower value of A3 for C5 is 0.47 instead of 0.446) and
        lambda (0.29).
    """

    matrix = np.array([
        [[4.33, 6.33, 8], [3.67, 5.67, 7.67], [5.67, 7.67, 9.33], [5, 7, 8.67], [3, 5, 7], [3.67, 5.67, 7.67], [1.67, 3.67, 5.67]],
        [[7.67, 9.33, 10], [6.33, 8.33, 9.67], [0, 0.67, 2.33], [5.67, 7.67, 9], [3.67, 5.67, 7.67], [6.33, 8.33, 9.67], [5, 7, 8.67]],
        [[6.33, 8.33, 9.67], [2.33, 4.33, 6.33], [1.67, 3.67, 5.67], [7.67, 9.33, 10], [5.67, 7.67, 9.33], [7, 8.67, 9.67], [4.33, 6.33, 8.33]]
    ], dtype=float)

    criteria_types = np.array([1, 1, -1, 1, -1, 1, 1])
    weights = np.array([0.114, 0.106, 0.103, 0.092, 0.092, 0.088, 0.084])
    weights = weights / np.sum(weights)

    f_aroman = fAROMAN()
    f_aroman(matrix, weights, criteria_types)
    steps = f_aroman.intermediate_results

    table_12 = np.array([
        [[0, 0.35, 0.65], [0.18, 0.45, 0.73], [0.61, 0.82, 1], [0, 0.4, 0.73], [0, 0.32, 0.63], [0, 0.33, 0.67], [0, 0.28, 0.57]],
        [[0.59, 0.88, 1], [0.54, 0.82, 1], [0, 0.07, 0.25], [0.13, 0.53, 0.8], [0.11, 0.42, 0.74], [0.44, 0.78, 1], [0.48, 0.76, 1]],
        [[0.35, 0.71, 0.94], [0, 0.27, 0.55], [0.18, 0.39, 0.61], [0.53, 0.87, 1], [0.42, 0.74, 1], [0.56, 0.83, 1], [0.38, 0.67, 0.95]],
    ])
    table_13 = np.array([
        [[0.27, 0.45, 0.74], [0.26, 0.52, 0.99], [0.51, 0.90, 1.58], [0.31, 0.50, 0.81], [0.21, 0.46, 0.95], [0.23, 0.43, 0.76], [0.13, 0.36, 0.83]],
        [[0.48, 0.67, 0.92], [0.45, 0.76, 1.26], [0, 0.08, 0.39], [0.35, 0.55, 0.84], [0.26, 0.53, 1.04], [0.40, 0.63, 0.95], [0.38, 0.69, 1.27]],
        [[0.39, 0.59, 0.89], [0.17, 0.39, 0.82], [0.14, 0.43, 0.96], [0.48, 0.67, 0.93], [0.41, 0.71, 1.26], [0.47, 0.65, 0.95], [0.32, 0.63, 1.22]],
    ])

    np.testing.assert_allclose(steps['Min-max normalized matrix']['data'], table_12, atol=0.006)
    np.testing.assert_allclose(steps['Vector normalized matrix']['data'], table_13, atol=0.025)
    np.testing.assert_allclose(steps['Lambda (λ)']['data'], [0.29], atol=0.005)
    # A2 is the best candidate, followed by A3 and A1 (Table 17)
    assert (f_aroman.rank() == [3, 1, 2]).all()

def test_fAROMAN_lambda_with_weights_not_summing_to_one():
    """
        lambda of Eq. (32) is the share of the weights of the cost criteria, so it has to stay in [0, 1] for fuzzy
        weights whose modal values do not sum to one, e.g. linguistic weights.
    """

    matrix = np.array([
        [[3, 4, 5], [4, 5, 6], [8, 9, 9]],
        [[6, 7, 8], [4, 5, 6], [1, 2, 3]],
        [[5, 6, 7], [2, 3, 4], [3, 4, 5]],
    ])
    fuzzy_weights = np.array([[5, 7, 9], [7, 9, 9], [3, 5, 7]])
    types = np.array([1, -1, 1])

    f_aroman = fAROMAN()
    f_aroman(matrix, fuzzy_weights, types)

    np.testing.assert_allclose(f_aroman.intermediate_results['Lambda (λ)']['data'], [9 / 21])

def test_fCOCOSO():
    """
        Test verifying correctness of the fuzzy COCOSO method combined with Triangular Fuzzy Number
        Reference value: Ulutaş, A., Popovic, G., Radanov, P., Stanujkic, D., & Karabasevic, D. (2021). A new hybrid fuzzy PSI-PIPRECIA-CoCoSo MCDM based approach to solving the transportation company selection problem. Technological and Economic Development of Economy, 27(5), 1227-1249.
    """

    matrix = np.array([
        [[0.193, 0.408, 0.612],[0.572, 0.774, 0.939],[0.500, 0.700, 0.900],[0.500, 0.700, 0.900], [0.193, 0.408, 0.612],[0.332, 0.535, 0.736],[0.368, 0.572, 0.774]],
        [[0.300, 0.500, 0.700],[0.572, 0.774, 0.939],[0.408, 0.612, 0.814],[0.100, 0.300, 0.500], [0.368, 0.572, 0.774], [0.500, 0.700, 0.900],[0.612, 0.814, 0.959]],
        [[0.408, 0.612, 0.814],[0.572, 0.774, 0.939],[0.612, 0.814, 0.959],[0.856, 0.979, 1.000], [0.612, 0.814, 0.959], [0.856, 0.979, 1.000],[0.814, 0.959, 1.000]],
        [[0.125, 0.332, 0.535],[0.241, 0.451, 0.654],[0.612, 0.814, 0.959],[0.100, 0.300, 0.500], [0.368, 0.572, 0.774],[0.572, 0.774, 0.939],[0.612, 0.814, 0.959]],
        [[0.125, 0.332, 0.535],[0.241, 0.451, 0.654],[0.572, 0.774, 0.939],[0.535, 0.736, 0.919], [0.408, 0.612, 0.814],[0.814, 0.959, 1.000],[0.612, 0.814, 0.959]],
    ])

    weights = np.array([
        [0.056, 0.259, 0.852], [0.026, 0.073, 0.252] , [0.038, 0.114, 0.393], [0.021, 0.070, 0.283], [0.047, 0.180, 0.634], [0.039, 0.138, 0.537], [0.051, 0.167, 0.638]
    ])

    types = np.array([-1, 1, 1, 1, -1, 1, 1])

    f_cocoso = fCOCOSO()
    calculated_result = f_cocoso(matrix, weights, types)
    steps = f_cocoso.intermediate_results

    # Table 13
    reference_S = np.array([[0.066, 0.541, 2.991], [0.062, 0.516, 2.845], [0.111, 0.608, 2.892], [0.082, 0.603, 3.094], [0.101, 0.657, 3.227]])
    reference_P = np.array([[3.075, 6.373, 6.946], [2.472, 6.338, 6.933], [4.135, 6.398, 6.934], [2.668, 6.466, 6.950], [3.630, 6.560, 6.964]])
    np.testing.assert_allclose(steps['Sum of comparability (S)']['data'], reference_S, atol=0.001)
    np.testing.assert_allclose(steps['Sum of power weights (P)']['data'], reference_P, atol=0.001)

    # Table 14. The paper computes fb from the rounded minimum S_l = 0.062 (0.06244 unrounded), which changes fb by up to
    # 0.7%, so fb and the final scores are compared with a relative tolerance.
    reference_fa = np.array([[0.063, 0.197, 0.606], [0.051, 0.195, 0.596], [0.085, 0.200, 0.599], [0.055, 0.202, 0.612], [0.075, 0.206, 0.621]])
    reference_fb = np.array([[2.308, 11.304, 51.052], [2.000, 10.886, 48.692], [3.463, 12.395, 49.450], [2.402, 12.342, 52.715], [3.097, 13.250, 54.866]])
    reference_fc = np.array([[0.308, 0.678, 0.975], [0.249, 0.673, 0.959], [0.417, 0.687, 0.964], [0.270, 0.694, 0.986], [0.366, 0.708, 1.000]])
    np.testing.assert_allclose(steps['Fuzzy score fa']['data'], reference_fa, atol=0.001)
    np.testing.assert_allclose(steps['Fuzzy score fb']['data'], reference_fb, rtol=0.01)
    np.testing.assert_allclose(steps['Fuzzy score fc']['data'], reference_fc, atol=0.001)

    # Table 16
    reference_result = np.array([9.096, 8.680, 9.226, 9.427, 9.946])
    np.testing.assert_allclose(calculated_result, reference_result, rtol=0.01)
    assert (f_cocoso.rank() == [4, 5, 3, 2, 1]).all()


def test_fCOCOSO_rejects_alternative_worst_on_every_criterion():
    """
        An alternative with the worst value on every criterion has all normalized values equal to zero, so the fb
        strategy divides by the zero minimum of S and P (Rasoanaivo et al., 2024). fCOCOSO has to name the alternative
        instead of returning NaN scores.
    """

    matrix = np.array([
        [[3, 4, 5], [4, 5, 6], [8, 9, 9]],
        [[6, 7, 8], [4, 5, 6], [2, 3, 4]],
        [[1, 1, 2], [7, 8, 9], [1, 1, 2]],
    ], dtype=float)
    weights = np.array([0.3, 0.3, 0.4])
    types = np.array([1, -1, 1])

    with pytest.raises(RuntimeError, match=r"Alternatives \[3\] have the worst value on every criterion"):
        fCOCOSO()(matrix, weights, types)

def test_fCODAS():
    """
        Test verifying correctness of the fuzzy CODAS method combined with Triangular Fuzzy Number
        Reference value: Kundakci, N., & Arman, K. (2023). A novel combined fuzzy MCDM approach based on IMF-SWARA and F-CODAS for consulting firm selection. Ege Academic Review, 23(4), 639-652.

        Average fuzzy decision matrix from Table 14, fuzzy weights from Table 12, C9 (consulting fee) is a cost
        criterion, theta = 0.02. The paper normalizes by the largest upper bound (Table 15, e.g. C3 of A1:
        (7.0, 8.8, 9.8) / 9.8) and uses the weighted distances of Eqs. (25) and (27), the TFN form of the
        distances of Keshavarz Ghorabaee et al. (2017). Tables 15-20 are compared (two or three decimals).
    """
    # Table 14: rows are criteria, columns A1..A3
    matrix = np.array([
        [(8.2, 9.6, 10.0), (6.2, 8.2, 9.6), (7.0, 8.8, 9.8)],
        [(7.4, 9.0, 9.8), (6.2, 8.2, 9.6), (8.2, 9.6, 10.0)],
        [(7.0, 8.8, 9.8), (6.2, 8.0, 9.4), (6.6, 8.6, 9.8)],
        [(7.8, 9.4, 10.0), (6.6, 8.6, 9.8), (7.0, 8.6, 9.6)],
        [(7.8, 9.2, 9.8), (7.8, 9.4, 10.0), (6.6, 8.6, 9.8)],
        [(7.0, 9.0, 10.0), (7.8, 9.2, 9.8), (7.8, 9.2, 9.8)],
        [(5.8, 7.8, 9.4), (7.0, 8.8, 9.8), (7.8, 9.4, 10.0)],
        [(8.2, 9.4, 9.8), (7.0, 8.8, 9.8), (5.8, 7.8, 9.4)],
        [(3750, 3750, 3750), (3200, 3200, 3200), (2700, 2700, 2700)],
        [(7.4, 9.2, 10.0), (7.0, 8.6, 9.6), (6.6, 8.4, 9.6)],
    ]).transpose(1, 0, 2)
    weights = np.array([
        (0.168, 0.178, 0.190), (0.061, 0.071, 0.082), (0.126, 0.136, 0.148), (0.165, 0.173, 0.184),
        (0.085, 0.098, 0.111), (0.048, 0.059, 0.070), (0.043, 0.054, 0.066), (0.054, 0.064, 0.075),
        (0.090, 0.100, 0.111), (0.059, 0.067, 0.076),
    ])
    types = np.array([1, 1, 1, 1, 1, 1, 1, 1, -1, 1])

    f_codas = fCODAS()
    calculated_result = f_codas(matrix, weights, types)
    steps = f_codas.intermediate_results

    table_15 = np.array([
        [(0.82, 0.96, 1.00), (0.62, 0.82, 0.96), (0.70, 0.88, 0.98)],
        [(0.74, 0.90, 0.98), (0.62, 0.82, 0.96), (0.82, 0.96, 1.00)],
        [(0.71, 0.90, 1.00), (0.63, 0.82, 0.96), (0.67, 0.88, 1.00)],
        [(0.78, 0.94, 1.00), (0.66, 0.86, 0.98), (0.70, 0.86, 0.96)],
        [(0.78, 0.92, 0.98), (0.78, 0.94, 1.00), (0.66, 0.86, 0.98)],
        [(0.70, 0.90, 1.00), (0.78, 0.92, 0.98), (0.78, 0.92, 0.98)],
        [(0.58, 0.78, 0.94), (0.70, 0.88, 0.98), (0.78, 0.94, 1.00)],
        [(0.84, 0.96, 1.00), (0.71, 0.90, 1.00), (0.59, 0.80, 0.96)],
        [(0.00, 0.00, 0.00), (0.15, 0.15, 0.15), (0.28, 0.28, 0.28)],
        [(0.74, 0.92, 1.00), (0.70, 0.86, 0.96), (0.66, 0.84, 0.96)],
    ]).transpose(1, 0, 2)
    table_16 = np.array([
        [(0.14, 0.17, 0.19), (0.10, 0.15, 0.18), (0.12, 0.16, 0.19)],
        [(0.04, 0.06, 0.08), (0.04, 0.06, 0.08), (0.05, 0.07, 0.08)],
        [(0.09, 0.12, 0.15), (0.08, 0.11, 0.14), (0.09, 0.12, 0.15)],
        [(0.13, 0.16, 0.18), (0.11, 0.15, 0.18), (0.12, 0.15, 0.18)],
        [(0.07, 0.09, 0.11), (0.07, 0.09, 0.11), (0.06, 0.08, 0.11)],
        [(0.03, 0.05, 0.07), (0.04, 0.05, 0.07), (0.04, 0.05, 0.07)],
        [(0.02, 0.04, 0.06), (0.03, 0.05, 0.06), (0.03, 0.05, 0.07)],
        [(0.05, 0.06, 0.07), (0.04, 0.06, 0.07), (0.03, 0.05, 0.07)],
        [(0.00, 0.00, 0.00), (0.01, 0.01, 0.02), (0.03, 0.03, 0.03)],
        [(0.04, 0.06, 0.08), (0.04, 0.06, 0.07), (0.04, 0.06, 0.07)],
    ]).transpose(1, 0, 2)
    table_17 = np.array([
        (0.10, 0.15, 0.18), (0.04, 0.06, 0.08), (0.08, 0.11, 0.14), (0.11, 0.15, 0.18), (0.06, 0.08, 0.11),
        (0.03, 0.05, 0.07), (0.02, 0.04, 0.06), (0.03, 0.05, 0.07), (0.00, 0.00, 0.00), (0.04, 0.06, 0.07),
    ])
    np.testing.assert_allclose(steps['Normalized matrix']['data'], table_15, atol=0.0051)
    # A1/C2 l = 0.0451 and A3/C3 l = 0.0849 are printed as 0.04 and 0.09
    np.testing.assert_allclose(steps['Weighted normalized matrix']['data'], table_16, atol=0.0055)
    np.testing.assert_allclose(steps['Fuzzy Negative Solution (NS)']['data'], table_17, atol=0.0055)

    # Tables 18-20
    np.testing.assert_allclose(steps['D1 distances (Euclidean)']['data'], [0.076, 0.038, 0.068], atol=0.0006)
    np.testing.assert_allclose(steps['D2 distances (Hamming)']['data'], [0.071, 0.036, 0.064], atol=0.0006)
    np.testing.assert_allclose(steps['Relative Assessment Matrix (RA)']['data'], [
        [0, 0.073, 0.008], [-0.073, 0, -0.058], [-0.008, 0.058, 0]], atol=0.0006)
    np.testing.assert_allclose(calculated_result, [0.082, -0.131, 0.049], atol=0.0011)
    assert (f_codas.rank() == [1, 3, 2]).all()


def test_fCODAS_euclidean_hamming():
    """
        Test verifying correctness of the fuzzy CODAS method combined with Triangular Fuzzy Number
        Method: Panchal, D., Chatterjee, P., Shukla, R. K., Choudhury, T., & Tamosaitiene, J. (2017). Integrated Fuzzy AHP-Codas Framework for Maintenance Decision in Urea Fertilizer Industry. Economic Computation & Economic Cybernetics Studies & Research, 51(3).
        Decision matrix: Narang, M., Joshi, M. C., & Pal, A. K. (2021). A hybrid fuzzy COPRAS-base-criterion method for multi-criteria decision making. Soft Computing, 25(13), 8391-8399.
        Reference value: hand calculation with Eqs. (10)-(20) of Panchal et al. (2017), tau = 0.02 as in the paper,
        with the unweighted Euclidean and Hamming distances.
        The paper prints only some columns of its decision matrices (Tables 9-13), so its example cannot be
        reproduced. Eq. (19) prints 1 in both branches of the threshold function; 0 for |x| < tau is used, as in
        Keshavarz Ghorabaee et al. (2017).

        Normalization (max upper bound c_j: 9, 9, 9): C1 is a cost criterion, e.g. A1 (3, 4, 5) -> (1 - 5/9,
        1 - 4/9, 1 - 3/9). NS is the componentwise minimum of the weighted matrix: C1 (0, 0, 1/9) * 0.394 from A4 (8, 9, 9),
        C2 (2, 3, 4) * 0.084 / 9 and C3 (1, 2, 3) * 0.522 / 9.
    """

    matrix = np.array([
        [[3, 4, 5],[4, 5, 6],[8, 9, 9]],
        [[6, 7, 8],[4, 5, 6],[1, 2, 3]],
        [[5, 6, 7],[2, 3, 4],[3, 4, 5]],
        [[8, 9, 9],[2, 3, 4],[2, 3, 4]],
        [[7, 8, 9],[7, 8, 9],[5, 6, 7]],
    ])

    weights = np.array([0.394, 0.084, 0.522])
    types = np.array([-1, 1, 1])
    f_codas = fCODAS(distance_1=euclidean_distance, distance_2=hamming_distance)

    calculated_result = f_codas(matrix, weights, types)
    steps = f_codas.intermediate_results

    np.testing.assert_allclose(
        steps['Fuzzy Negative Solution (NS)']['data'],
        [np.array([0, 0, 1]) * 0.394 / 9, np.array([2, 3, 4]) * 0.084 / 9, np.array([1, 2, 3]) * 0.522 / 9], atol=1e-12)
    np.testing.assert_allclose(
        steps['D1 distances (Euclidean)']['data'],
        [1.0594, 0.1637, 0.4063, 0.1005, 0.5446], atol=5e-5)
    np.testing.assert_allclose(
        steps['D2 distances (Hamming)']['data'],
        [1.8289, 0.2749, 0.6982, 0.1740, 0.9236], atol=5e-5)

    reference_result = np.array([8.2675, -3.9811, -0.6515, -4.8016, 1.1668])
    np.testing.assert_allclose(calculated_result, reference_result, atol=5e-5)
    assert (f_codas.rank() == [1, 4, 3, 5, 2]).all()

def test_fCOPRAS():
    """
        Test verifying correctness of the fuzzy COPRAS method combined with Triangular Fuzzy Number
        Reference value: Narang, M., Joshi, M. C., & Pal, A. K. (2021). A hybrid fuzzy COPRAS-base-criterion method for multi-criteria decision making. Soft Computing, 25(13), 8391-8399.

        The paper prints only the ratings of DM1 (Table 6), not the aggregated decision matrix. The aggregated
        matrix below is Table 7 divided by the weights and multiplied by u_j = 9 (Eq. (9)), rounded to thirds
        (minimum, mean and maximum of three ratings from Table 2); it reproduces Table 7 to 0.001. The weights
        (0.394, 0.084, 0.523) from Table 5 sum to 1.001 and are rescaled to 1. The steps are compared with
        Tables 7 and 8 (two decimals) and the result with Table 9 (Q_i and N_i). Table 9 gives Q_1 = 1.014 from
        the rounded Q of Table 8; the unrounded value is 1.012.
    """

    third = 1 / 3
    matrix = np.array([
        [[3, 4 + third, 6], [3, 4 + 2 * third, 6], [7, 8 + third, 9]],
        [[5, 6 + 2 * third, 8], [3, 4 + 2 * third, 6], [1, 2 + 2 * third, 4]],
        [[5, 6, 7], [1, 2 + third, 4], [3, 4, 5]],
        [[7, 8 + 2 * third, 9], [1, 2 + third, 4], [2, 3 + 2 * third, 5]],
        [[7, 8 + third, 9], [7, 8 + third, 9], [4, 5 + 2 * third, 7]],
    ])

    weights = np.array([0.394, 0.084, 0.523])
    weights = weights / weights.sum()
    types = np.array([-1, 1, 1])

    f_copras = fCOPRAS()

    calculated_result = f_copras(matrix, weights, types)
    steps = f_copras.intermediate_results

    table_7 = np.array([
        [(0.131, 0.190, 0.263), (0.028, 0.044, 0.056), (0.407, 0.484, 0.523)],
        [(0.219, 0.292, 0.350), (0.028, 0.044, 0.056), (0.058, 0.155, 0.232)],
        [(0.219, 0.263, 0.306), (0.009, 0.022, 0.037), (0.174, 0.232, 0.291)],
        [(0.306, 0.379, 0.394), (0.009, 0.022, 0.037), (0.116, 0.213, 0.291)],
        [(0.306, 0.365, 0.394), (0.065, 0.078, 0.084), (0.232, 0.329, 0.407)],
    ])
    np.testing.assert_allclose(
        steps['Weighted normalized matrix']['data'], table_7, atol=0.001)

    # Table 8: S+, S- and Q
    np.testing.assert_allclose(steps['Benefit aggregation (Tp)']['data'], [
        (0.43, 0.53, 0.58), (0.09, 0.20, 0.29), (0.18, 0.25, 0.33), (0.13, 0.23, 0.33), (0.30, 0.41, 0.49)],
        atol=0.0051)
    np.testing.assert_allclose(steps['Cost aggregation (Tm)']['data'], [
        (0.13, 0.19, 0.26), (0.22, 0.29, 0.35), (0.22, 0.26, 0.31), (0.31, 0.38, 0.39), (0.31, 0.37, 0.39)],
        atol=0.006)  # A5: 0.365 of Table 7 is printed as 0.37
    np.testing.assert_allclose(steps['Relative significance (Q)']['data'], [
        (0.63, 0.97, 1.45), (0.23, 0.48, 0.81), (0.35, 0.57, 0.85), (0.25, 0.45, 0.70), (0.43, 0.64, 0.86)],
        atol=0.0061)

    # Table 9: Q_i and N_i
    np.testing.assert_allclose(
        steps['Defuzzified relative significance (Q)']['data'],
        [1.014, 0.508, 0.590, 0.470, 0.642], atol=0.003)
    np.testing.assert_allclose(
        calculated_result, np.array([100, 50.07, 58.13, 46.31, 63.26]) / 100, atol=0.0015)
    assert (f_copras.rank() == [1, 4, 3, 5, 2]).all()


def test_fCOPRAS_zero_cost_sum():
    """
        Eq. (13) divides by the sum of the weighted cost criteria, so a zero sum raises an error naming the
        alternative instead of returning NaN or 0.
    """
    matrix = np.array([
        [[0, 1, 2], [2, 3, 4]],
        [[1, 2, 3], [3, 4, 5]],
        [[2, 3, 4], [1, 2, 3]],
    ])
    weights = np.array([0.5, 0.5])
    types = np.array([-1, 1])

    with pytest.raises(RuntimeError, match=r"Alternatives \[0\]"):
        fCOPRAS()(matrix, weights, types)


@pytest.mark.parametrize("normalization", [
    sum_normalization, max_normalization, linear_normalization,
    minmax_normalization, waspas_normalization, cocoso_normalization,
])
def test_fCOPRAS_rejects_type_aware_normalization(normalization):
    """
        Eq. (9) of Narang et al. (2021) ignores the criteria types and Eq. (13) handles the cost criteria, so a
        normalization that reverses cost criteria would reverse them twice (fCOPRAS always has cost criteria).
    """
    matrix = np.array([
        [[1, 2, 3], [2, 3, 4]],
        [[2, 3, 4], [3, 4, 5]],
        [[3, 4, 5], [1, 2, 3]],
    ])
    weights = np.array([0.5, 0.5])

    with pytest.raises(ValueError, match="reversed twice"):
        fCOPRAS(normalization)(matrix, weights, np.array([-1, 1]))


@pytest.mark.parametrize("normalization", [saw_normalization, vector_normalization, sqrt_normalization])
def test_fCOPRAS_accepts_type_agnostic_normalization(normalization):
    matrix = np.array([
        [[1, 2, 3], [2, 3, 4]],
        [[2, 3, 4], [3, 4, 5]],
        [[3, 4, 5], [1, 2, 3]],
    ])
    fCOPRAS(normalization)(matrix, np.array([0.5, 0.5]), np.array([-1, 1]))


def test_fEDAS():
    """
        Test verifying correctness of the fuzzy EDAS method combined with Triangular Fuzzy Number
        Reference value: Yılmaz, M., & Atan, T. (2021). Hospital site selection using fuzzy EDAS method: case study application for districts of Istanbul. Journal of Intelligent & Fuzzy Systems, (Preprint), 1-12. https://doi.org/10.3233/JIFS-201757

        Average decision matrix from Table 5, weights from Table 3, C21-C24 are cost criteria. The steps are
        compared with Tables 5-8 (three decimals).

        Feeding Tables 6 and 7 of the paper through Eqs. (20)-(24) reproduces Tables 8 and 9, but several cells of
        Tables 5 and 6 contradict Eqs. (9) and (15)-(19), and the final ranking of the paper (A3 > A2 > A1) follows
        from them. Following the equations gives A2 > A3 > A1. The cells corrected below are:
        - Table 5: AV of C34 is (0.478, 0.667, 0.822); the paper prints 0.811 as the upper bound, which also changes
          PDA of A1 and A2 and NDA of A3 on C34.
        - Table 6: A2 and A3 have the same ratings on C22 and C23 (Table 4), but only A3 gets a positive distance.
        - Tables 6 and 7: the ratings A3/C13, A2/C31 and A2/C41 equal the average, so k(x - av) = 0. The paper
          counts (-0.179, 0, 0.179) both as a positive and as a negative distance; Eq. (9) allows at most one of
          them. With the three-decimal values of Table 5, k(av - x) is about 1e-4 > 0, so only NDA is kept.
        - Table 6: PDA of A2/C24 is printed as 0 although k(av - x) = 0.004 > 0.
        - Table 6: the lower bound of A1/C41 is printed as -0.179 instead of -0.107; Table 8 uses -0.107.
        - Table 6: the rows C43, C51 and C52 are misprinted for A2 and A3 (e.g. A2/C43 (-0.400, 0, 0)).
        The final scores are therefore compared with a hand calculation of Eqs. (8)-(24).
        Before this fix NSN (Eq. (23)) was not reordered after 1 - x and gave (u, m, l) TFNs.
    """
    matrix = np.array([
        [
            [0.500, 0.700, 0.867], [0.700, 0.867, 0.967], [0.767, 0.933, 1.000], [0.700, 0.867, 0.967],
            [0.300, 0.500, 0.700], [0.767, 0.933, 1.000], [0.300, 0.500, 0.700], [0.767, 0.933, 1.000],
            [0.633, 0.800, 0.933], [0.567, 0.767, 0.900], [0.500, 0.667, 0.800], [0.900, 1.000, 1.000],
            [0.500, 0.700, 0.867], [0.700, 0.867, 0.967], [0.833, 0.967, 1.000], [0.700, 0.867, 0.967],
            [0.700, 0.867, 0.967]
        ],
        [
            [0.767, 0.900, 0.967], [0.767, 0.933, 1.000], [0.900, 1.000, 1.000], [0.633, 0.833, 0.967],
            [0.200, 0.367, 0.567], [0.700, 0.867, 0.967], [0.367, 0.567, 0.733], [0.833, 0.967, 1.000], 
            [0.567, 0.733, 0.867], [0.767, 0.900, 0.967], [0.500, 0.700, 0.867], [0.833, 0.967, 1.000], 
            [0.633, 0.833, 0.967], [0.633, 0.833, 0.967], [0.767, 0.933, 1.000], [0.700, 0.867, 0.967], 
            [0.700, 0.900, 1.000]
        ],
        [
            [0.767, 0.933, 1.000], [0.833, 0.967, 1.000], [0.833, 0.967, 1.000], [0.567, 0.767, 0.933],
            [0.200, 0.367, 0.567], [0.700, 0.867, 0.967], [0.433, 0.633, 0.800], [0.900, 1.000, 1.000],
            [0.700, 0.867, 0.967], [0.633, 0.800, 0.900], [0.433, 0.633, 0.800], [0.767, 0.933, 1.000],
            [0.500, 0.700, 0.900], [0.700, 0.867, 0.967], [0.833, 0.967, 1.000], [0.767, 0.933, 1.000],
            [0.633, 0.833, 0.967]
        ]
    ])

    weights = np.array([
        [0.700, 0.867, 0.967],
        [0.767, 0.933, 1.000],
        [0.900, 1.000, 1.000],
        [0.767, 0.933, 1.000],
        [0.633, 0.833, 0.967],
        [0.833, 0.967, 1.000],
        [0.300, 0.500, 0.700],
        [0.900, 1.000, 1.000],
        [0.633, 0.833, 0.967],
        [0.833, 0.967, 1.000],
        [0.433, 0.633, 0.800],
        [0.767, 0.933, 1.000],
        [0.633, 0.833, 0.967],
        [0.633, 0.833, 0.967],
        [0.833, 0.967, 1.000],
        [0.633, 0.833, 0.967],
        [0.833, 0.967, 1.000],
    ])
    types = np.array([1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])

    f_edas = fEDAS()

    calculated_result = f_edas(matrix, weights, types)
    steps = f_edas.intermediate_results

    # Table 5, average solution (C34 corrected)
    table_5_av = np.array([
        (0.678, 0.844, 0.944),
        (0.767, 0.922, 0.989),
        (0.833, 0.967, 1.000),
        (0.633, 0.822, 0.956),
        (0.233, 0.411, 0.611),
        (0.722, 0.889, 0.978),
        (0.367, 0.567, 0.744),
        (0.833, 0.967, 1.000),
        (0.633, 0.800, 0.922),
        (0.656, 0.822, 0.922),
        (0.478, 0.667, 0.811),
        (0.833, 0.967, 1.000),
        (0.544, 0.744, 0.911),
        (0.678, 0.856, 0.967),
        (0.811, 0.956, 1.000),
        (0.722, 0.889, 0.978),
        (0.678, 0.867, 0.978)
    ])
    table_5_av[10, 2] = 0.822
    np.testing.assert_allclose(
        steps['Average decision matrix (AV)']['data'], table_5_av, atol=0.0011)

    # Tables 6 and 7: rows are criteria, columns are A1..A3
    table_6 = np.array([
        [(0.000, 0.000, 0.000), (-0.216, 0.068, 0.351), (-0.216, 0.108, 0.392)],
        [(0.000, 0.000, 0.000), (-0.249, 0.012, 0.261), (-0.174, 0.050, 0.261)],
        [(0.000, 0.000, 0.000), (-0.107, 0.036, 0.179), (-0.179, 0.000, 0.179)],
        [(0.000, 0.000, 0.000), (0.000, 0.000, 0.000), (-0.373, 0.069, 0.484)],
        [(0.000, 0.000, 0.000), (0.000, 0.000, 0.000), (-0.796, 0.106, 0.982)],
        [(0.000, 0.000, 0.000), (0.000, 0.000, 0.000), (-0.283, 0.026, 0.322)],
        [(-0.596, 0.119, 0.795), (0.000, 0.000, 0.000), (0.000, 0.000, 0.000)],
        [(0.000, 0.000, 0.000), (-0.179, 0.000, 0.179), (-0.107, 0.036, 0.179)],
        [(-0.368, 0.000, 0.382), (0.000, 0.000, 0.000), (-0.283, 0.085, 0.425)],
        [(0.000, 0.000, 0.000), (-0.194, 0.097, 0.389), (0.000, 0.000, 0.000)],
        [(-0.477, 0.000, 0.494), (-0.477, 0.051, 0.545), (0.000, 0.000, 0.000)],
        [(-0.179, 0.036, 0.179), (-0.179, 0.000, 0.179), (0.000, 0.000, 0.000)],
        [(0.000, 0.000, 0.000), (-0.379, 0.121, 0.576), (0.000, 0.000, 0.000)],
        [(-0.320, 0.013, 0.347), (-0.400, 0.000, 0.000), (0.000, 0.013, 0.347)],
        [(-0.181, 0.012, 0.205), (-0.253, 0.000, 0.000), (0.000, 0.012, 0.205)],
        [(0.000, 0.000, 0.000), (-0.322, 0.000, 0.000), (0.000, 0.052, 0.322)],
        [(-0.330, 0.000, 0.344), (-0.330, 0.040, 0.383), (0.000, 0.000, 0.000)]
    ]).transpose(1, 0, 2)
    table_7 = np.array([
        [(-0.230, 0.176, 0.541), (0.000, 0.000, 0.000), (0.000, 0.000, 0.000)],
        [(-0.224, 0.062, 0.324), (0.000, 0.000, 0.000), (0.000, 0.000, 0.000)],
        [(-0.179, 0.036, 0.250), (0.000, 0.000, 0.000), (-0.179, 0.000, 0.179)],
        [(-0.318, 0.055, 0.415), (-0.401, 0.014, 0.415), (0.000, 0.000, 0.000)],
        [(-0.743, 0.212, 1.115), (0.000, 0.000, 0.000), (0.000, 0.000, 0.000)],
        [(-0.245, 0.052, 0.322), (0.000, 0.000, 0.000), (0.000, 0.000, 0.000)],
        [(0.000, 0.000, 0.000), (0.000, 0.000, 0.000), (-0.556, 0.119, 0.775)],
        [(-0.179, 0.036, 0.250), (-0.179, 0.000, 0.179), (0.000, 0.000, 0.000)],
        [(0.000, 0.000, 0.000), (-0.297, 0.085, 0.453), (0.000, 0.000, 0.000)],
        [(-0.306, 0.069, 0.444), (0.000, 0.000, 0.000), (-0.306, 0.028, 0.361)],
        [(0.000, 0.000, 0.000), (0.000, 0.000, 0.000), (-0.494, 0.051, 0.580)],
        [(0.000, 0.000, 0.000), (-0.179, 0.000, 0.179), (-0.179, 0.036, 0.250)],
        [(-0.439, 0.061, 0.561), (0.000, 0.000, 0.000), (-0.485, 0.061, 0.561)],
        [(0.000, 0.000, 0.000), (-0.347, 0.027, 0.400), (0.000, 0.000, 0.000)],
        [(0.000, 0.000, 0.000), (-0.205, 0.024, 0.253), (0.000, 0.000, 0.000)],
        [(-0.283, 0.026, 0.322), (-0.283, 0.026, 0.322), (0.000, 0.000, 0.000)],
        [(0.000, 0.000, 0.000), (0.000, 0.000, 0.000), (-0.344, 0.040, 0.410)]
    ]).transpose(1, 0, 2)
    C13, C22, C23, C24, C31, C34, C41, C43, C51, C52 = 2, 4, 5, 6, 7, 10, 11, 13, 14, 15
    pda = np.asarray(steps['Positive Distance from Average (PDA)']['data'], dtype=float)
    nda = np.asarray(steps['Negative Distance from Average (NDA)']['data'], dtype=float)
    pda_cells = [(0, C34), (1, C34), (1, C22), (1, C23), (1, C24), (2, C13), (1, C31), (1, C41), (0, C41),
                 (1, C43), (2, C43), (1, C51), (2, C51), (1, C52), (2, C52)]
    nda_cells = [(2, C34)]
    for cells, table, calculated in ((pda_cells, table_6, pda), (nda_cells, table_7, nda)):
        mask = np.ones(table.shape[:2], dtype=bool)
        for cell in cells:
            mask[cell] = False
        np.testing.assert_allclose(calculated[mask], table[mask], atol=0.0015)

    np.testing.assert_allclose(pda[1, C22], pda[2, C22])
    np.testing.assert_allclose(pda[1, C23], pda[2, C23])
    np.testing.assert_allclose(pda[0, C41], [-0.107, 0.036, 0.179], atol=0.0015)
    for i, j in ((2, C13), (1, C31), (1, C41)):
        np.testing.assert_allclose(pda[i, j], 0)

    # Table 8, SN (C34 of A3 differs, see above)
    np.testing.assert_allclose(steps['Weighted negative distances (SN)']['data'], [
        (-2.285, 0.699, 4.458), (-1.363, 0.151, 2.160), (-1.527, 0.241, 2.747)], atol=0.014)

    # Hand calculation of Eqs. (20)-(24)
    np.testing.assert_allclose(steps['Weighted positive distances (SP)']['data'], [
        (-1.3362, 0.1168, 2.3819), (-2.2659, 0.4832, 4.3292), (-2.0959, 0.4897, 3.8369)], atol=5e-5)
    np.testing.assert_allclose(steps['Fuzzy appraisal scores']['data'], [
        (-2.6160, 0.2041, 3.0966), (-1.9641, 0.7061, 3.7624), (-2.1764, 0.6625, 3.5570)], atol=5e-5)
    np.testing.assert_allclose(calculated_result, [0.2283, 0.8348, 0.6810], atol=5e-5)
    assert (f_edas.rank() == [3, 1, 2]).all()

def test_fERVD():
    """
        Test verifying correctness of the fuzzy ERVD method combined with Triangular Fuzzy Number
        Decision problem: Shojaeimehr, S., & Rahmani, D. (2022). Risk management of photovoltaic power plants using a novel fuzzy multi-criteria decision-making method based on prospect theory: A sustainable development approach. Energy Conversion and Management: X, 16, 100293.
        Reference value: Self-made analytic calculation
    """
    matrix = np.array([
        [[5,6.5,8], [5,6.5,8], [5,6.5,8], [4,5,6],  [4,5,6],  [5,6.5,8]],   # A1
        [[7,8,9],   [5,6.5,8], [7,8,9],   [4,5,6],  [5,6.5,8], [4,5,6]],    # A2
        [[5,6.5,8], [7,8,9],   [8,10,10], [4,5,6],  [2,3.5,5], [5,6.5,8]],  # A3
        [[7,8,9],   [5,6.5,8], [5,6.5,8], [5,6.5,8], [5,6.5,8], [5,6.5,8]], # A4
        [[8,10,10], [8,10,10], [8,10,10], [7,8,9],  [7,8,9],  [4,5,6]],    # A5
        [[8,10,10], [5,6.5,8], [8,10,10], [7,8,9],  [7,8,9],  [4,5,6]],    # A6
        [[7,8,9],   [4,5,6],   [8,10,10], [5,6.5,8], [4,5,6],  [2,3.5,5]]   # A7
    ], dtype=float)
    ref = np.array([
        [4, 5, 6],
        [4, 5, 6],
        [4, 5, 6],
        [5, 6.5, 8],    
        [4, 5, 6],
        [4, 5, 6],
    ])
    criteria_types = np.array([1, 1, 1, 1, 1, 1])
    weights = np.array([
        [0.7, 0.8, 0.9],
        [0.5, 0.65, 0.8],
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.4, 0.5, 0.6],
        [0.2, 0.35, 0.5]
    ])

    f_ervd = fERVD()
    calculated_result = f_ervd(matrix, weights, criteria_types, ref_point = ref)
    reference_result = np.array([-0.070, -0.047 , -0.082, -0.008,  0.050, 0.026, -0.068])

    assert (calculated_result == reference_result).all() or np.abs(np.sum(calculated_result - reference_result)) < 0.05
    assert (f_ervd.rank() == [6, 4, 7, 3, 1, 2, 5]).all()


def test_fERVD_value_matrix():
    """
        Test verifying the value function of the fuzzy ERVD method against the worked example of
        Shojaeimehr, S., & Rahmani, D. (2022). Risk management of photovoltaic power plants using a novel fuzzy multi-criteria decision-making method based on prospect theory: A sustainable development approach. Energy Conversion and Management: X, 16, 100293.

        Decision matrix from Table 6 and the weights and reference points of Section 4, alpha = 0.88, lambda = 2.25
        (the text says 0.25, but Table 8 is computed with 2.25). Table 8 is obtained with the reference point
        (4, 5, 6) for C3 instead of the (5, 6.5, 8) given in the text, and its entries 0.97 in column C2 are 0.097. The
        separations S+ and S- and the relative closeness of the paper cannot be reproduced from its own Table 8 (e.g. its
        relative closeness of A2, 0.077, does not follow from its S+ and S- with Eq. 19), so only the value matrix and the
        ideal solutions are compared.
    """

    matrix = np.array([
        [[5, 6.5, 8], [5, 6.5, 8], [5, 6.5, 8], [4, 5, 6], [4, 5, 6], [5, 6.5, 8]],
        [[7, 8, 9], [5, 6.5, 8], [7, 8, 9], [4, 5, 6], [5, 6.5, 8], [4, 5, 6]],
        [[5, 6.5, 8], [7, 8, 9], [8, 10, 10], [4, 5, 6], [2, 3.5, 5], [5, 6.5, 8]],
        [[7, 8, 9], [5, 6.5, 8], [5, 6.5, 8], [5, 6.5, 8], [5, 6.5, 8], [5, 6.5, 8]],
        [[8, 10, 10], [8, 10, 10], [8, 10, 10], [7, 8, 9], [7, 8, 9], [4, 5, 6]],
        [[8, 10, 10], [5, 6.5, 8], [8, 10, 10], [7, 8, 9], [7, 8, 9], [4, 5, 6]],
        [[7, 8, 9], [4, 5, 6], [8, 10, 10], [5, 6.5, 8], [4, 5, 6], [2, 3.5, 5]],
    ], dtype=float)
    weights = np.array([[0.7, 0.8, 0.9], [0.5, 0.65, 0.8], [0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.4, 0.5, 0.6], [0.2, 0.35, 0.5]])
    reference_point = np.array([[4, 5, 6], [4, 5, 6], [4, 5, 6], [5, 6.5, 8], [4, 5, 6], [4, 5, 6]], dtype=float)
    types = np.ones(6, dtype=int)

    f_ervd = fERVD()
    f_ervd(matrix, weights, types, ref_point=reference_point, _alpha=0.88, _lambda=2.25, d=0.4)
    steps = f_ervd.intermediate_results

    table_8 = np.array([
        [[0.136, 0.155, 0.175], [0.097, 0.126, 0.155], [0.019, 0.039, 0.058], [-0.287, -0.239, -0.192], [0, 0, 0], [0.047, 0.083, 0.118]],
        [[0.242, 0.277, 0.311], [0.097, 0.126, 0.155], [0.035, 0.069, 0.104], [-0.287, -0.239, -0.192], [0.085, 0.106, 0.128], [0, 0, 0]],
        [[0.136, 0.155, 0.175], [0.173, 0.225, 0.277], [0.048, 0.096, 0.144], [-0.287, -0.239, -0.192], [-0.287, -0.239, -0.192], [0.047, 0.083, 0.118]],
        [[0.242, 0.277, 0.311], [0.097, 0.126, 0.155], [0.019, 0.039, 0.058], [0, 0, 0], [0.085, 0.106, 0.128], [0.047, 0.083, 0.118]],
        [[0.337, 0.385, 0.433], [0.24, 0.313, 0.384], [0.048, 0.096, 0.144], [0.085, 0.106, 0.128], [0.152, 0.19, 0.229], [0, 0, 0]],
        [[0.337, 0.385, 0.433], [0.097, 0.126, 0.155], [0.048, 0.096, 0.144], [0.085, 0.106, 0.128], [0.152, 0.19, 0.229], [0, 0, 0]],
        [[0.242, 0.277, 0.311], [0, 0, 0], [0.048, 0.096, 0.144], [0, 0, 0], [0, 0, 0], [-0.266, -0.186, -0.106]],
    ])
    np.testing.assert_allclose(np.asarray(steps['Value-weighted normalized matrix']['data'], dtype=float), table_8, atol=0.002)

    # A+ and A- of Step 5; the paper prints A- without the minus signs of the losses
    v_plus = np.asarray(steps['Positive ideal solution (v+)']['data'], dtype=float)
    v_minus = np.asarray(steps['Negative ideal solution (v-)']['data'], dtype=float)
    np.testing.assert_allclose(v_plus[:, 1], [0.433, 0.384, 0.144, 0.128, 0.229, 0.118], atol=0.002)
    np.testing.assert_allclose(v_minus[:, 1], [0.136, 0, 0.019, -0.287, -0.287, -0.266], atol=0.002)

def test_fERVD_value_of_tfn_straddling_the_reference_point():
    """
        The modal values decide whether a TFN is a gain or a loss (Eqs. 15-16 of Shojaeimehr & Rahmani, 2022), so a TFN
        that straddles the reference point has to give a valid TFN instead of mixing gains and losses per component.
    """

    matrix = np.array([[[4, 6, 7]], [[5, 5.5, 6]], [[2, 3, 4]], [[6, 8, 9]]], dtype=float)
    reference_point = np.array([[5, 5.5, 6]], dtype=float)

    f_ervd = fERVD()
    f_ervd(matrix, np.array([1.0]), np.array([1]), ref_point=reference_point)
    values = np.asarray(f_ervd.intermediate_results['Value-weighted normalized matrix']['data'], dtype=float)

    assert np.all(values[:, 0, 0] <= values[:, 0, 1]) and np.all(values[:, 0, 1] <= values[:, 0, 2])
    # the modal value 6 of A1 is above the modal value 5.5 of the reference point, so A1 is a gain
    assert np.all(values[0, 0] > 0)

def test_fMABAC():
    """
        Test verifying correctness of the fuzzy MABAC method combined with Triangular Fuzzy Number
        Reference value: Bozanic, D., Tešić, D., & Milićević, J. (2018). A hybrid fuzzy AHP-MABAC model: Application in the Serbian Army–The selection of the location for deep wading as a technique of crossing the river by tanks. Decision Making: Applications in Management and Engineering, 1(1), 143-164.

        Quantified decision matrix from Section 5, FAHP weights from Table 7. The paper prints the columns C1, C2,
        C6 and C7 of the matrices N, V and Q and the border area G (two decimals); they are compared here, Q in
        absolute value because its minus signs are lost in the text layer of the PDF. The defuzzified criteria
        functions are compared with Table 9 (expression (2)).
        Table 8 cannot be reproduced: the computed fuzzy S are about 0.065 wider on both sides for every
        alternative, which points to the unprinted columns C3-C5, and the means of Table 8 differ from Table 9 by
        up to 0.004 (A1, A4, A5), while the means computed here agree with Table 9 to 0.001.
    """

    matrix = np.array([
        [[115, 120, 126], [3, 4, 5], [4, 5, 5], [0.9, 1.1, 1.3],
            [2, 3, 4], [1.3, 1.5, 1.7], [1, 1, 2]],
        [[134, 140, 147], [4, 5, 5], [2, 3, 4], [0.7, 0.9, 1.2],
            [1, 1, 2], [1.1, 1.3, 1.5], [3, 4, 5]],
        [[105, 110, 115], [4, 5, 5], [3, 4, 5], [1.05, 1.2, 1.4],
            [4, 5, 5, ], [1.4, 1.6, 1.8], [2, 3, 4]],
        [[120, 125, 130], [2, 3, 4], [1, 1, 2], [0.8, 1, 1.2],
            [3, 4, 5], [1.3, 1.5, 1.7], [1, 1, 2]],
        [[153, 160, 170], [3, 4, 5], [4, 5, 5], [0.6, 0.7, 0.8],
            [4, 5, 5], [1, 1.2, 1.4], [3, 4, 5]],
        [[114, 118, 126], [2, 3, 4], [2, 3, 4], [1.1, 1.15, 1.25],
            [3, 4, 5], [1.3, 1.5, 1.7], [2, 3, 4]],
    ])

    weights = np.array([0.243, 0.159, 0.182, 0.097, 0.125, 0.071, 0.123])
    types = np.array([-1, 1, -1, -1, 1, -1, 1])

    f_mabac = fMABAC()

    calculated_result = f_mabac(matrix, weights, types)
    steps = f_mabac.intermediate_results
    printed = [0, 1, 5, 6]

    normalized = np.array([
        [(0.68, 0.77, 0.85), (0.33, 0.67, 1), (0.13, 0.38, 0.63), (0, 0, 0.25)],
        [(0.35, 0.46, 0.55), (0.67, 1, 1), (0.38, 0.63, 0.88), (0.5, 0.75, 1)],
        [(0.85, 0.92, 1), (0.67, 1, 1), (0, 0.25, 0.5), (0.25, 0.5, 0.75)],
        [(0.62, 0.69, 0.77), (0, 0.33, 0.67), (0.13, 0.38, 0.63), (0, 0, 0.25)],
        [(0, 0.15, 0.26), (0.33, 0.67, 1), (0.5, 0.75, 1), (0.5, 0.75, 1)],
        [(0.68, 0.8, 0.86), (0, 0.33, 0.67), (0.13, 0.38, 0.63), (0.25, 0.5, 0.75)],
    ])
    weighted = np.array([
        [(0.41, 0.43, 0.45), (0.21, 0.27, 0.32), (0.08, 0.10, 0.12), (0.12, 0.12, 0.15)],
        [(0.33, 0.36, 0.38), (0.27, 0.32, 0.32), (0.10, 0.12, 0.13), (0.18, 0.22, 0.25)],
        [(0.45, 0.47, 0.49), (0.27, 0.32, 0.32), (0.07, 0.09, 0.11), (0.15, 0.18, 0.22)],
        [(0.39, 0.41, 0.43), (0.16, 0.21, 0.27), (0.08, 0.10, 0.12), (0.12, 0.12, 0.15)],
        [(0.24, 0.28, 0.31), (0.21, 0.27, 0.32), (0.11, 0.12, 0.14), (0.18, 0.22, 0.25)],
        [(0.41, 0.44, 0.45), (0.16, 0.21, 0.27), (0.08, 0.10, 0.12), (0.15, 0.18, 0.22)],
    ])
    border = np.array([(0.36, 0.39, 0.41), (0.21, 0.26, 0.30), (0.08, 0.10, 0.12), (0.15, 0.17, 0.20)])
    # columns C1, C2 and C7
    distance = np.array([
        [(0, 0.04, 0.08), (0.09, 0, 0.11), (0.08, 0.05, 0)],
        [(0.08, 0.04, 0.01), (0.03, 0.06, 0.11), (0.02, 0.05, 0.09)],
        [(0.04, 0.08, 0.12), (0.03, 0.06, 0.11), (0.05, 0.01, 0.06)],
        [(0.02, 0.02, 0.07), (0.14, 0.05, 0.06), (0.08, 0.05, 0)],
        [(0.17, 0.11, 0.06), (0.09, 0, 0.11), (0.02, 0.05, 0.09)],
        [(0, 0.05, 0.09), (0.14, 0.05, 0.06), (0.05, 0.01, 0.06)],
    ])

    np.testing.assert_allclose(
        np.asarray(steps['Normalized matrix']['data'])[:, printed], normalized, atol=0.0051)
    np.testing.assert_allclose(
        np.asarray(steps['Weighted normalized matrix']['data'])[:, printed], weighted, atol=0.0051)
    np.testing.assert_allclose(
        np.asarray(steps['Border Approximation Area (G)']['data'])[printed], border, atol=0.0051)
    np.testing.assert_allclose(
        np.abs(np.asarray(steps['Distance matrix (Q)']['data'])[:, [0, 1, 6]]), distance, atol=0.0051)

    reference_result = np.array([-0.071, 0.032, 0.113, 0.053, -0.014, 0.029])
    np.testing.assert_allclose(calculated_result, reference_result, atol=0.001)
    assert (f_mabac.rank() == [6, 3, 1, 2, 5, 4]).all()

def test_fMAIRCA():
    """
        Test verifying correctness of the fuzzy MAIRCA method combined with Triangular Fuzzy Number
        Reference value: Boral, S., Howard, I., Chaturvedi, S. K., McKee, K., & Naikan, V. N. A. (2020). An integrated approach for fuzzy failure modes and effects analysis using fuzzy AHP and fuzzy MAIRCA. Engineering Failure Analysis, 108, 104195.

        Aggregated decision matrix from Table 7, fuzzy weights from Table 4, total gaps and ranking from Table 11.
        The failure modes are ranked in ascending order of the total gap.
    """

    matrix = np.array([
        [[2.333, 4.333, 6.333], [4.333, 6.333, 8.333], [6.333, 8.333, 9.667]],
        [[0.667, 2.333, 4.333], [8.333, 9.667, 10], [0.667, 2.333, 4.333]],
        [[0.667, 2.333, 4.333], [7.667, 9.333, 10], [0.333, 1.333, 3]],
        [[1.667, 3.667, 5.667], [4.333, 6.333, 8.333], [6.333, 8.333, 9.667]],
        [[2.333, 4.333, 6.333], [5.667, 7.667, 9.333], [7.667, 9.333, 10]],
        [[4.333, 6.333, 8.333], [5.667, 7.667, 9.333], [1.667, 3.667, 5.667]],
        [[0.333, 1.333, 3], [9, 10, 10], [0.333, 1.333, 3]],
        [[0, 0.333, 1.667], [0, 0, 1], [0, 0, 1]],
    ])

    weights = np.array(
        [[0.293, 0.388, 0.565], [0.203, 0.267, 0.386], [0.234, 0.345, 0.420]])

    f_mairca = fMAIRCA()

    calculated_result = f_mairca(matrix, weights, types=None)
    reference_result = np.array([0.0986, 0.1103, 0.1121, 0.1004, 0.0963, 0.0986, 0.1147, 0.1291])

    np.testing.assert_allclose(calculated_result, reference_result, atol=1e-4)
    assert (f_mairca.rank() == [2, 5, 6, 4, 1, 3, 7, 8]).all()

def test_fMAIRCA_rejects_cost_criteria_with_type_agnostic_normalization():
    """
        Vector normalization treats every criterion as a benefit criterion, so fMAIRCA has to reject cost criteria
        instead of silently ignoring them.
    """

    matrix = np.array([
        [[3, 4, 5], [4, 5, 6], [8, 9, 9]],
        [[6, 7, 8], [4, 5, 6], [2, 3, 4]],
        [[3, 4, 5], [5, 6, 7], [6, 7, 8]],
    ])
    weights = np.array([0.3, 0.3, 0.4])
    types = np.array([1, -1, 1])

    with pytest.raises(ValueError, match="ignores the criteria types"):
        fMAIRCA()(matrix, weights, types)

    preferences = fMAIRCA(normalization=minmax_normalization)(matrix, weights, types)
    assert preferences.shape == (3,)

def test_fMARCOS():
    """
        Test verifying correctness of the fuzzy MARCOS method combined with Triangular Fuzzy Number
        Reference value: Stanković, M., Stević, Ž., Das, D. K., Subotić, M., & Pamučar, D. (2020). A new fuzzy MARCOS method for road traffic risk analysis. Mathematics, 8(3), 457.

        Decision matrix from Table 2, aggregated weights from Section 4, all criteria are benefit criteria. The
        printed rows of Tables 4 and 5 (AAI, A1-A3, A23-A25, A36-A38 and ID) and Table 6 are compared.
        Before this fix AAI and ID were whole TFNs chosen by their lower or upper bound, e.g. ID of C2 was A16
        (7, 7, 9) instead of (7, 9, 9) and AAI of C2 was (1, 1, 3) instead of (1, 1, 1).
        The paper divides by sums of rounded values (e.g. D = (1.454, 6.785, 27.103) against (1.458, 6.785,
        27.040) here), so K, f(K) and f(Ki) agree to 0.5%. Table 6 ranks ties with dense ranks (A3 and A38 are
        identical, as are A13 and A27), so ranks below A13 are one lower there than here.
    """

    matrix = np.array([
        # A1
        [(1,1,1), (1,1,3), (1,1,1), (3,5,5), (3,5,5), (3,3,5)],
        # A2
        [(1,1,3), (1,1,3), (1,1,1), (1,1,1), (1,3,3), (1,1,3)],
        # A3
        [(3,3,5), (1,1,3), (1,1,1), (1,1,1), (1,1,1), (1,1,3)],
        # A4
        [(3,5,5), (1,1,1), (1,1,1), (3,5,5), (1,1,1), (1,1,3)],
        # A5
        [(1,1,3), (1,1,3), (7,9,9), (1,1,1), (1,1,1), (1,1,1)],
        # A6
        [(3,3,5), (1,1,1), (1,1,1), (1,1,3), (1,3,3), (1,1,3)],
        # A7
        [(1,3,3), (1,1,3), (1,1,1), (3,3,5), (1,1,1), (5,5,7)],
        # A8
        [(5,5,7), (1,1,3), (1,1,1), (1,1,1), (1,3,3), (1,3,3)],
        # A9
        [(1,1,1), (1,1,3), (1,1,1), (1,1,1), (5,7,7), (1,1,3)],
        # A10
        [(5,7,7), (1,1,3), (1,1,1), (1,1,1), (1,1,1), (1,3,3)],
        # A11
        [(1,1,3), (1,1,3), (1,1,1), (1,1,1), (1,1,1), (1,1,3)],
        # A12
        [(3,5,5), (1,1,3), (7,9,9), (1,1,1), (1,1,1), (1,1,1)],
        # A13
        [(3,5,5), (1,3,3), (1,1,1), (1,1,3), (1,1,1), (1,1,3)],
        # A14
        [(3,3,5), (3,5,5), (1,1,1), (1,1,3), (1,1,1), (1,3,3)],
        # A15
        [(1,1,3), (3,3,5), (1,1,1), (1,1,3), (1,1,1), (1,3,3)],
        # A16
        [(1,1,3), (7,7,9), (1,1,1), (1,1,3), (1,1,1), (1,1,1)],
        # A17
        [(3,3,5), (7,9,9), (1,1,1), (1,3,3), (1,1,1), (1,3,3)],
        # A18
        [(3,3,5), (7,7,9), (7,9,9), (1,1,1), (1,1,1), (1,3,3)],
        # A19
        [(3,3,5), (5,7,7), (1,1,1), (3,3,5), (1,1,1), (3,3,5)],
        # A20
        [(1,1,3), (7,7,9), (1,1,1), (5,5,7), (1,3,3), (7,9,9)],
        # A21
        [(7,9,9), (5,7,7), (1,1,1), (1,1,1), (1,3,3), (1,1,3)],
        # A22
        [(5,5,7), (3,3,5), (1,1,1), (1,1,3), (1,1,1), (1,1,1)],
        # A23
        [(3,3,5), (3,5,5), (7,9,9), (7,7,9), (3,5,5), (7,9,9)],
        # A24
        [(1,1,3), (3,3,5), (1,1,1), (1,1,1), (1,1,1), (1,1,3)],
        # A25
        [(1,3,3), (3,5,5), (1,1,1), (1,1,3), (1,1,1), (1,1,1)],
        # A26
        [(5,5,7), (3,5,5), (1,1,1), (1,1,1), (1,1,1), (1,1,3)],
        # A27
        [(3,5,5), (1,3,3), (1,1,1), (1,1,3), (1,1,1), (1,1,3)],
        # A28
        [(1,1,3), (1,1,1), (1,1,1), (5,7,7), (3,5,5), (3,3,5)],
        # A29
        [(1,3,3), (1,1,3), (1,1,1), (1,1,3), (1,1,1), (1,1,1)],
        # A30
        [(1,3,3), (1,1,3), (1,1,1), (1,1,3), (1,1,1), (1,1,3)],
        # A31
        [(1,1,1), (1,1,3), (1,1,1), (1,1,3), (1,1,1), (1,3,3)],
        # A32
        [(1,1,3), (1,3,3), (1,1,1), (3,5,5), (1,3,3), (1,1,3)],
        # A33
        [(1,3,3), (1,3,3), (7,9,9), (1,1,3), (1,1,1), (5,5,7)],
        # A34
        [(1,1,3), (1,1,1), (1,1,1), (1,1,1), (1,1,1), (1,1,3)],
        # A35
        [(1,3,3), (1,1,1), (1,1,1), (1,1,1), (1,1,1), (1,1,1)],
        # A36
        [(1,1,3), (1,1,3), (1,1,1), (1,1,3), (1,3,3), (1,1,3)],
        # A37
        [(5,5,7), (1,1,3), (1,1,1), (1,1,1), (1,3,3), (3,3,5)],
        # A38
        [(3,3,5), (1,1,3), (1,1,1), (1,1,1), (1,1,1), (1,1,3)]
    ], dtype=float)

    criteria_types = np.array([1, 1, 1, 1, 1, 1])
    weights = np.array([
        [0.098, 0.174, 0.336],   # w1
        [0.133, 0.254, 0.471],   # w2
        [0.100, 0.203, 0.411],   # w3
        [0.064, 0.119, 0.234],   # w4
        [0.083, 0.149, 0.263],   # w5
        [0.060, 0.102, 0.185]    # w6
    ])
    f_marcos = fMARCOS()

    calculated_result = f_marcos(matrix, weights, criteria_types)
    steps = f_marcos.intermediate_results
    printed = [0, 1, 2, 3, 23, 24, 25, 36, 37, 38, 39]

    table_4 = np.array([
        [(0.111, 0.111, 0.111), (0.111, 0.111, 0.111), (0.111, 0.111, 0.111), (0.111, 0.111, 0.111), (0.143, 0.143, 0.143), (0.111, 0.111, 0.111)],  # AAI
        [(0.111, 0.111, 0.111), (0.111, 0.111, 0.333), (0.111, 0.111, 0.111), (0.333, 0.556, 0.556), (0.429, 0.714, 0.714), (0.333, 0.333, 0.556)],  # A1
        [(0.111, 0.111, 0.333), (0.111, 0.111, 0.333), (0.111, 0.111, 0.111), (0.111, 0.111, 0.111), (0.143, 0.429, 0.429), (0.111, 0.111, 0.333)],  # A2
        [(0.333, 0.333, 0.556), (0.111, 0.111, 0.333), (0.111, 0.111, 0.111), (0.111, 0.111, 0.111), (0.143, 0.143, 0.143), (0.111, 0.111, 0.333)],  # A3
        [(0.333, 0.333, 0.556), (0.333, 0.556, 0.556), (0.778, 1, 1), (0.778, 0.778, 1), (0.429, 0.714, 0.714), (0.778, 1, 1)],  # A23
        [(0.111, 0.111, 0.333), (0.333, 0.333, 0.556), (0.111, 0.111, 0.111), (0.111, 0.111, 0.111), (0.143, 0.143, 0.143), (0.111, 0.111, 0.333)],  # A24
        [(0.111, 0.333, 0.333), (0.333, 0.556, 0.556), (0.111, 0.111, 0.111), (0.111, 0.111, 0.333), (0.143, 0.143, 0.143), (0.111, 0.111, 0.111)],  # A25
        [(0.111, 0.111, 0.333), (0.111, 0.111, 0.333), (0.111, 0.111, 0.111), (0.111, 0.111, 0.333), (0.143, 0.429, 0.429), (0.111, 0.111, 0.333)],  # A36
        [(0.556, 0.556, 0.778), (0.111, 0.111, 0.333), (0.111, 0.111, 0.111), (0.111, 0.111, 0.111), (0.143, 0.429, 0.429), (0.333, 0.333, 0.556)],  # A37
        [(0.333, 0.333, 0.556), (0.111, 0.111, 0.333), (0.111, 0.111, 0.111), (0.111, 0.111, 0.111), (0.143, 0.143, 0.143), (0.111, 0.111, 0.333)],  # A38
        [(0.778, 1, 1), (0.778, 1, 1), (0.778, 1, 1), (0.778, 0.778, 1), (0.714, 1, 1), (0.778, 1, 1)],  # ID
    ])
    table_5 = np.array([
        [(0.011, 0.019, 0.037), (0.015, 0.028, 0.052), (0.011, 0.023, 0.046), (0.007, 0.013, 0.026), (0.012, 0.021, 0.038), (0.007, 0.011, 0.021)],  # AAI
        [(0.011, 0.019, 0.037), (0.015, 0.028, 0.157), (0.011, 0.023, 0.046), (0.021, 0.066, 0.13), (0.035, 0.106, 0.188), (0.02, 0.034, 0.103)],  # A1
        [(0.011, 0.019, 0.112), (0.015, 0.028, 0.157), (0.011, 0.023, 0.046), (0.007, 0.013, 0.026), (0.012, 0.064, 0.113), (0.007, 0.011, 0.062)],  # A2
        [(0.033, 0.058, 0.187), (0.015, 0.028, 0.157), (0.011, 0.023, 0.046), (0.007, 0.013, 0.026), (0.012, 0.021, 0.038), (0.007, 0.011, 0.062)],  # A3
        [(0.033, 0.058, 0.187), (0.044, 0.141, 0.262), (0.077, 0.203, 0.411), (0.05, 0.092, 0.234), (0.035, 0.106, 0.188), (0.046, 0.102, 0.185)],  # A23
        [(0.011, 0.019, 0.112), (0.044, 0.085, 0.262), (0.011, 0.023, 0.046), (0.007, 0.013, 0.026), (0.012, 0.021, 0.038), (0.007, 0.011, 0.062)],  # A24
        [(0.011, 0.058, 0.112), (0.044, 0.141, 0.262), (0.011, 0.023, 0.046), (0.007, 0.013, 0.078), (0.012, 0.021, 0.038), (0.007, 0.011, 0.021)],  # A25
        [(0.011, 0.019, 0.112), (0.015, 0.028, 0.157), (0.011, 0.023, 0.046), (0.007, 0.013, 0.078), (0.012, 0.064, 0.113), (0.007, 0.011, 0.062)],  # A36
        [(0.054, 0.096, 0.261), (0.015, 0.028, 0.157), (0.011, 0.023, 0.046), (0.007, 0.013, 0.026), (0.012, 0.064, 0.113), (0.02, 0.034, 0.103)],  # A37
        [(0.033, 0.058, 0.187), (0.015, 0.028, 0.157), (0.011, 0.023, 0.046), (0.007, 0.013, 0.026), (0.012, 0.021, 0.038), (0.007, 0.011, 0.062)],  # A38
        [(0.076, 0.174, 0.336), (0.103, 0.254, 0.471), (0.077, 0.203, 0.411), (0.05, 0.092, 0.234), (0.059, 0.149, 0.263), (0.046, 0.102, 0.185)],  # ID
    ])
    np.testing.assert_allclose(
        np.asarray(steps['Normalized matrix']['data'])[printed], table_4, atol=0.0006)
    np.testing.assert_allclose(
        np.asarray(steps['Weighted matrix']['data'])[printed], table_5, atol=0.0011)

    # Table 6 for A1, A2, A3, A23, A24, A25, A36, A37, A38
    alternatives = [0, 1, 2, 22, 23, 24, 35, 36, 37]
    np.testing.assert_allclose(steps['Defuzzified D']['data'], [9.283], rtol=0.005)
    np.testing.assert_allclose(np.asarray(steps['f(K-)']['data'])[alternatives], [
        (0.006, 0.031, 0.173), (0.004, 0.018, 0.135), (0.005, 0.017, 0.134), (0.016, 0.078, 0.383),
        (0.005, 0.019, 0.142), (0.005, 0.030, 0.145), (0.004, 0.018, 0.148), (0.007, 0.029, 0.184),
        (0.005, 0.017, 0.134)], rtol=0.005, atol=0.0006)
    np.testing.assert_allclose(np.asarray(steps['f(K+)']['data'])[alternatives], [
        (0.056, 0.257, 1.143), (0.031, 0.147, 0.891), (0.041, 0.144, 0.890), (0.140, 0.653, 2.536),
        (0.045, 0.160, 0.942), (0.045, 0.249, 0.961), (0.031, 0.147, 0.981), (0.058, 0.240, 1.220),
        (0.041, 0.144, 0.890)], rtol=0.005, atol=0.0006)
    np.testing.assert_allclose(np.asarray(steps['Defuzzified K-']['data'])[alternatives],
        [3.445, 2.337, 2.330, 8.184, 2.519, 3.095, 2.476, 3.464, 2.330], rtol=0.005)
    np.testing.assert_allclose(np.asarray(steps['Defuzzified K+']['data'])[alternatives],
        [0.466, 0.322, 0.321, 1.099, 0.346, 0.416, 0.343, 0.472, 0.321], rtol=0.005)
    np.testing.assert_allclose(np.asarray(steps['Defuzzified f(K-)']['data'])[alternatives],
        [0.050, 0.035, 0.035, 0.118, 0.037, 0.045, 0.037, 0.051, 0.035], atol=0.0006)
    np.testing.assert_allclose(np.asarray(steps['Defuzzified f(K+)']['data'])[alternatives],
        [0.371, 0.252, 0.251, 0.882, 0.271, 0.333, 0.267, 0.373, 0.251], atol=0.0011)
    np.testing.assert_allclose(calculated_result[alternatives],
        [0.181, 0.084, 0.083, 1.082, 0.097, 0.144, 0.095, 0.185, 0.083], atol=0.0021)

    rank = f_marcos.rank()
    # dense ranks of Table 6: 15, 29, 30, 1, 27, 20, 28, 14, 30
    np.testing.assert_array_equal(rank[[0, 22, 24, 36]], [15, 1, 20, 14])
    np.testing.assert_array_equal(rank[[23, 35, 1]], [28, 29, 30])
    assert rank[2] == rank[37] == 31.5

def test_fMARCOS_integer_matrix():
    """
        An integer decision matrix gives the same scores as the same matrix of floats.
    """
    matrix = np.array([
        [[3, 4, 5], [4, 5, 6], [8, 9, 9]],
        [[6, 7, 8], [4, 5, 6], [1, 2, 3]],
        [[5, 6, 7], [2, 3, 4], [3, 4, 5]],
    ])
    weights = np.array([[0.2, 0.3, 0.4], [0.2, 0.3, 0.4], [0.2, 0.3, 0.4]])
    types = np.array([1, -1, 1])
    np.testing.assert_allclose(
        fMARCOS()(matrix, weights, types), fMARCOS()(matrix.astype(float), weights, types))


def test_fMOORA():
    """
        Test verifying correctness of the fuzzy MOORA method combined with Triangular Fuzzy Number
        Reference value: Karande, P., & Chakraborty, S. (2012). A Fuzzy-MOORA approach for ERP system selection. Decision Science Letters, 1(1), 11-21.
    """

    matrix = np.array([
        [[0.6, 0.8, 1], [0.6, 0.8, 1], [0.4, 0.6, 0.8], [0.2, 0.4, 0.6], [0.8, 1, 1]],
        [[0.4, 0.6, 0.8], [0.6, 0.8, 1], [0.4, 0.6, 0.8],
            [0.8, 1, 1], [0.2, 0.4, 0.6]],
        [[0.8, 1, 1], [0.4, 0.6, 0.8], [0.6, 0.8, 1], [0, 0.2, 0.4], [0, 0.2, 0.4]],
        [[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [
            0.4, 0.6, 0.8], [0.6, 0.8, 1], [0.4, 0.6, 0.8]]
    ])

    weights = np.array([0.364, 0.271, 0.203, 0.094, 0.068])
    types = np.array([-1, 1, 1, 1, 1])

    f_moora = fMOORA()

    calculated_result = f_moora(matrix, weights, types)
    steps = f_moora.intermediate_results

    # Table 4. The published weights sum to 0.999, so the weight of efficiency is 0.094 instead of 0.093, which
    # changes the sums by up to 0.0015 and the indexes by up to 0.001.
    reference_Sp = np.array([[0.133, 0.186, 0.234], [0.138, 0.191, 0.237], [0.095, 0.148, 0.202], [0.115, 0.168, 0.220]])
    reference_Sm = np.array([[0.087, 0.115, 0.144], [0.058, 0.087, 0.115], [0.115, 0.144, 0.144], [0.029, 0.058, 0.087]])
    np.testing.assert_allclose(steps['Profit sum (Sp)']['data'], reference_Sp, atol=0.002)
    np.testing.assert_allclose(steps['Cost sum (Sm)']['data'], reference_Sm, atol=0.001)

    reference_result = np.array([0.0713, 0.1034, 0.0355, 0.1113])
    np.testing.assert_allclose(calculated_result, reference_result, atol=0.001)
    # A4 > A2 > A1 > A3
    assert (f_moora.rank() == [3, 2, 4, 1]).all()

def test_fMOORA_keeps_sign_of_benefit_minus_cost():
    """
        An alternative whose weighted cost sum exceeds its benefit sum must get a negative score and be ranked below
        an alternative with a positive Sp - Sm, instead of getting the magnitude of the difference.
    """

    matrix = np.array([
        [[8, 9, 10], [1, 2, 3]],
        [[1, 2, 3], [8, 9, 10]],
        [[4, 5, 6], [4, 5, 6]],
    ])
    weights = np.array([0.5, 0.5])
    types = np.array([1, -1])

    f_moora = fMOORA()
    preferences = f_moora(matrix, weights, types)

    assert preferences[0] > 0
    assert preferences[1] < 0
    assert (f_moora.rank() == [1, 3, 2]).all()

def test_fOCRA():
    """
        Test verifying correctness of the fuzzy OCRA method combined with Triangular Fuzzy Number
        Reference value: ULUTAŞ, A. (2019). Supplier selection by using a fuzzy integrated model for a textile company. Engineering Economics, 30(5), 579-590.

        Decision matrix from Table 6, weights from Table 5, C5 and C6 are cost criteria. All steps are compared
        with Table 7 (three decimals). Table 7 swaps the headers of the cost and benefit columns: the columns
        labelled I and I-bar hold the ratings of the benefit criteria (Eqs. (21)-(22)) and the columns labelled O
        and O-bar the ratings of the cost criteria (Eqs. (19)-(20)). Before this fix the fractions of Eqs. (19)
        and (21) divided the TFNs component by component instead of (a_l / b_u, a_m / b_m, a_u / b_l); the crisp
        scores were the same, the fuzzy ratings were not.
    """

    matrix = np.array([
        [[4.75, 5.75, 6.75], [5.5, 6.5, 7.5], [5, 6, 7], [3.75, 4.75, 5.75],
            [1.25, 2.25, 3.25], [1, 2, 3], [4.75, 5.75, 6.75], [5, 6, 7]],
        [[3.75, 4.75, 5.75], [4.5, 5.5, 6.5], [4.25, 5.25, 6.25], [5.75, 6.75, 7.75], [
            1.5, 2.5, 3.5], [1.75, 2.75, 3.75], [4.5, 5.5, 6.5], [5.25, 6.25, 7.25]],
        [[4.5, 5.5, 6.5], [4.75, 5.75, 6.75], [4.75, 5.75, 6.75], [4.25, 5.25, 6.25], [
            1, 2, 3], [1.75, 2.75, 3.75], [4, 5, 6], [5.75, 6.75, 7.75]],
        [[3, 4, 5], [4.25, 5.25, 6.25], [3.5, 4.5, 5.5], [3, 4, 5], [2, 3, 4],
            [1.5, 2.5, 3.5], [4.75, 5.75, 6.75], [5.25, 6.25, 7.25]],
        [[5, 6, 7], [3, 4, 5], [4.5, 5.5, 6.5], [3.25, 4.25, 5.25], [
            1.75, 2.75, 3.75], [1.25, 2.25, 3.25], [4.5, 5.5, 6.5], [5.5, 6.5, 7.5]]
    ])

    weights = np.array([0.19, 0.182, 0.122, 0.091, 0.198, 0.074, 0.078, 0.065])
    types = np.array([1, 1, 1, 1, -1, -1, 1, 1])

    f_ocra = fOCRA()

    calculated_result = f_ocra(matrix, weights, types)
    steps = f_ocra.intermediate_results

    np.testing.assert_allclose(steps['Cost performance rating (Is)']['data'], [
        (-0.113, 0.102, 0.748), (-0.148, 0.050, 0.643), (-0.115, 0.099, 0.742), (-0.175, 0.009, 0.563),
        (-0.152, 0.043, 0.631)], atol=0.0011)
    np.testing.assert_allclose(steps['Linear cost rating (Iss)']['data'], [
        (-0.676, 0.093, 0.923), (-0.711, 0.041, 0.818), (-0.678, 0.090, 0.917), (-0.738, 0, 0.738),
        (-0.715, 0.034, 0.806)], atol=0.0011)
    np.testing.assert_allclose(steps['Profit performance rating (Os)']['data'], [
        (-0.060, 0.266, 0.796), (-0.115, 0.197, 0.705), (-0.096, 0.221, 0.736), (-0.217, 0.071, 0.537),
        (-0.160, 0.141, 0.629)], atol=0.0011)
    np.testing.assert_allclose(steps['Linear profit rating (Oss)']['data'], [
        (-0.597, 0.195, 1.013), (-0.652, 0.126, 0.922), (-0.633, 0.150, 0.953), (-0.754, 0, 0.754),
        (-0.697, 0.070, 0.846)], atol=0.0011)
    np.testing.assert_allclose(steps['Aggregate performance (P)']['data'], [
        (-2.765, 0.288, 3.428), (-2.855, 0.167, 3.232), (-2.803, 0.240, 3.362), (-2.984, 0, 2.984),
        (-2.904, 0.104, 3.144)], atol=0.0021)

    reference_result = np.array([0.317, 0.181, 0.266, 0, 0.115])
    np.testing.assert_allclose(calculated_result, reference_result, atol=0.0011)
    assert (f_ocra.rank() == [1, 3, 2, 5, 4]).all()

def test_fPIV():
    """
        Test verifying correctness of the fuzzy PIV method combined with Triangular Fuzzy Number
        Reference value: Seraj, M., Yahya, S. M., Badruddin, I. A., Anqi, A. E., Asjad, M., & Khan, Z. A. (2019). Multi-response optimization of nanofluid-based IC engine cooling system using fuzzy method. Processes, 8(1), 30.

        Crisp responses from Table 3 as (x, x, x), fuzzy weights from Table 8. Viscosity and engine pumping power
        are cost criteria: only these types reproduce Table 9 (the old test used benefit criteria only and checked
        three ranks). Eq. (9) is the crisp vector normalization, which the default sqrt_normalization gives for
        (x, x, x); vector_normalization divides by the norm of all three components and gives the overall
        proximity indices of Table 9 divided by sqrt(3), with the same ranking.
    """

    raw_data = [
        [0.65, 2195, 0.70, 0.17, 35],
        [0.68, 2560, 0.79, 0.18, 24],
        [0.72, 3240, 0.99, 0.22, 30],
        [0.63, 2253, 0.71, 0.20, 32],
        [0.67, 2588, 0.80, 0.24, 22],
        [0.74, 2895, 1.01, 0.28, 31],
        [0.69, 2666, 0.81, 0.25, 25],
        [0.75, 3022, 1.00, 0.34, 31],
        [0.61, 2092, 0.68, 0.23, 29],
        [0.79, 3440, 0.75, 0.22, 33],
        [0.66, 2510, 0.51, 0.16, 28],
        [0.74, 3025, 0.59, 0.20, 30],
        [0.76, 3163, 0.61, 0.21, 26],
        [0.80, 3522, 0.74, 0.25, 31],
        [0.68, 2480, 0.50, 0.19, 30],
        [0.81, 3705, 0.76, 0.30, 33],
        [0.69, 2350, 0.52, 0.27, 29],
        [0.74, 2942, 0.62, 0.26, 27]
    ]

    fuzzy_matrix_list = [
        [[val, val, val] for val in row] 
        for row in raw_data
    ]

    matrix = np.array(fuzzy_matrix_list, dtype=float)

    criteria_types = np.array([1, 1, -1, -1, 1])
    weights = np.array([
        [0.7, 0.875, 0.975],
        [0.7, 0.85, 0.95],
        [0.075, 0.25, 0.45],
        [0.05, 0.20, 0.40],
        [0.80, 0.95, 1.0]
    ])
    table_9 = np.array([0.1688, 0.2265, 0.1473, 0.1999, 0.2556, 0.1722, 0.2249, 0.1722, 0.2431,
                        0.0717, 0.1790, 0.1202, 0.1385, 0.0836, 0.1659, 0.0650, 0.1978, 0.1633])

    f_piv = fPIV()
    calculated_result = f_piv(matrix, weights, criteria_types)
    np.testing.assert_allclose(calculated_result, table_9, atol=5e-5)
    np.testing.assert_array_equal(
        f_piv.rank(), [9, 16, 6, 14, 18, 11, 15, 10, 17, 2, 12, 4, 5, 3, 8, 1, 13, 7])

    f_piv_vector = fPIV(normalization=vector_normalization)
    calculated_vector = f_piv_vector(matrix, weights, criteria_types)
    np.testing.assert_allclose(np.asarray(calculated_vector) * np.sqrt(3), table_9, atol=5e-5)
    np.testing.assert_array_equal(f_piv_vector.rank(), f_piv.rank())

def test_fRAFSI():
    """
        Test verifying correctness of the fuzzy RAFSI method combined with Triangular Fuzzy Number
        Reference value: Božanić, D., Milić, A., Tešić, D., Salabun, W., & Pamučar, D. (2021). D numbers–FUCOM–fuzzy RAFSI model for selecting the group of construction machines for enabling mobility. Facta Universitatis, Series: Mechanical Engineering, 19(3), 447-471.

        Quantified matrix Xk, ideal and anti-ideal values from Step 2 and weights from Table 1; C4 is a cost
        criterion. The standardized matrix T, the normalized matrix N (two decimals) and Table 3 are compared.
        T prints A8/C3 as (2.5, 3, 5.4); (65, 75, 80) gives (2.5, 3.5, 4), which N uses (0.36, 0.5, 0.57).
        The paper rounds its intermediate values (it prints H = 1.71 for 1.714); the defuzzified Q agrees to 0.001.
    """

    decision_matrix = np.array([
        [
            [37, 40, 44],
            [1, 1, 2],
            [60, 70, 75],
            [6, 7, 7],
            [6, 7, 7],
            [2, 2, 2],
        ],
        [
            [22, 25, 27],
            [5.5, 6, 6],
            [75, 80, 85],
            [3.5, 5, 6.5],
            [1, 1, 2],
            [14, 14, 14],
        ],
        [
            [43, 45, 49],
            [3.5, 4, 4.5],
            [72, 75, 80],
            [1.5, 3, 4.5],
            [1, 1, 2],
            [14, 14, 14],
        ],
        [
            [25, 30, 33],
            [4, 5, 6],
            [75, 78, 80],
            [3.5, 5, 6.5],
            [1.5, 3, 4.5],
            [2, 2, 2],
        ],
        [
            [37, 40, 44],
            [1.5, 2, 2.5],
            [60, 70, 75],
            [6, 7, 7],
            [3.5, 5, 6.5],
            [15, 15, 15],
        ],
        [
            [37, 40, 44],
            [1.5, 2, 2.5],
            [60, 65, 70],
            [6, 7, 7],
            [6, 7, 7],
            [3, 3, 3],
        ],
        [
            [22, 25, 27],
            [4, 5, 6],
            [75, 80, 85],
            [3.5, 5, 6.5],
            [3.5, 5, 6.5],
            [1, 1, 1],
        ],
        [
            [43, 45, 49],
            [2, 3, 4],
            [65, 75, 80],
            [1.5, 3, 4.5],
            [1.5, 3, 4.5],
            [1, 1, 1],
        ],
    ])
    criteria_types = np.array([1, 1, 1, -1, 1, 1])
    ideal = np.array([65, 6, 100, 1, 7, 15])
    anti_ideal = np.array([15, 1, 50, 7, 1, 1])
    weights = np.array([0.304, 0.218, 0.162, 0.132, 0.117, 0.067])

    f_rafsi = fRAFSI()
    calculated_result = f_rafsi(decision_matrix, weights, criteria_types, ideal=ideal, anti_ideal=anti_ideal)
    steps = f_rafsi.intermediate_results

    standardized = np.array([
        [(3.2, 3.5, 3.9), (1, 1, 2), (2, 3, 3.5), (5.17, 6, 6), (5.17, 6, 6), (1.36, 1.36, 1.36)],
        [(1.7, 2, 2.2), (5.5, 6, 6), (3.5, 4, 4.5), (3.08, 4.33, 5.58), (1, 1, 1.83), (5.64, 5.64, 5.64)],
        [(3.8, 4, 4.4), (3.5, 4, 4.5), (3.2, 3.5, 4), (1.42, 2.67, 3.92), (1, 1, 1.83), (5.64, 5.64, 5.64)],
        [(2, 2.5, 2.8), (4, 5, 6), (3.5, 3.8, 4), (3.08, 4.33, 5.58), (1.42, 2.67, 3.92), (1.36, 1.36, 1.36)],
        [(3.2, 3.5, 3.9), (1.5, 2, 2.5), (2, 3, 3.5), (5.17, 6, 6), (3.08, 4.33, 5.58), (6, 6, 6)],
        [(3.2, 3.5, 3.9), (1.5, 2, 2.5), (2, 2.5, 3), (5.17, 6, 6), (5.17, 6, 6), (1.71, 1.71, 1.71)],
        [(1.7, 2, 2.2), (4, 5, 6), (3.5, 4, 4.5), (3.08, 4.33, 5.58), (3.08, 4.33, 5.58), (1, 1, 1)],
        [(3.8, 4, 4.4), (2, 3, 4), (2.5, 3.5, 4), (1.42, 2.67, 3.92), (1.42, 2.67, 3.92), (1, 1, 1)],
    ])
    normalized = np.array([
        [(0.46, 0.5, 0.56), (0.14, 0.14, 0.29), (0.29, 0.43, 0.5), (0.14, 0.14, 0.17), (0.74, 0.86, 0.86), (0.19, 0.19, 0.19)],
        [(0.24, 0.29, 0.31), (0.79, 0.86, 0.86), (0.5, 0.57, 0.64), (0.15, 0.2, 0.28), (0.14, 0.14, 0.26), (0.81, 0.81, 0.81)],
        [(0.54, 0.57, 0.63), (0.5, 0.57, 0.64), (0.46, 0.5, 0.57), (0.22, 0.32, 0.61), (0.14, 0.14, 0.26), (0.81, 0.81, 0.81)],
        [(0.29, 0.36, 0.4), (0.57, 0.71, 0.86), (0.5, 0.54, 0.57), (0.15, 0.2, 0.28), (0.2, 0.38, 0.56), (0.19, 0.19, 0.19)],
        [(0.46, 0.5, 0.56), (0.21, 0.29, 0.36), (0.29, 0.43, 0.5), (0.14, 0.14, 0.17), (0.44, 0.62, 0.8), (0.86, 0.86, 0.86)],
        [(0.46, 0.5, 0.56), (0.21, 0.29, 0.36), (0.29, 0.36, 0.43), (0.14, 0.14, 0.17), (0.74, 0.86, 0.86), (0.24, 0.24, 0.24)],
        [(0.24, 0.29, 0.31), (0.57, 0.71, 0.86), (0.5, 0.57, 0.64), (0.15, 0.2, 0.28), (0.44, 0.62, 0.8), (0.14, 0.14, 0.14)],
        [(0.54, 0.57, 0.63), (0.29, 0.43, 0.57), (0.36, 0.5, 0.57), (0.22, 0.32, 0.61), (0.2, 0.38, 0.56), (0.14, 0.14, 0.14)],
    ])
    np.testing.assert_allclose(steps['Standardized matrix (phi)']['data'], standardized, atol=0.0051)
    np.testing.assert_allclose(steps['Normalized matrix (gamma)']['data'], normalized, atol=0.0051)

    # Table 3
    np.testing.assert_allclose(steps['Fuzzy criteria function (Q)']['data'], [
        (0.335, 0.385, 0.448), (0.418, 0.464, 0.509), (0.449, 0.493, 0.589), (0.350, 0.436, 0.516),
        (0.361, 0.433, 0.502), (0.354, 0.408, 0.455), (0.361, 0.443, 0.526), (0.347, 0.445, 0.563)], atol=0.0015)
    reference_result = np.array([0.3871, 0.4637, 0.5018, 0.4351, 0.4326, 0.4068, 0.4435, 0.4484])
    np.testing.assert_allclose(calculated_result, reference_result, atol=0.001)
    assert (f_rafsi.rank() == [8, 2, 1, 5, 6, 7, 4, 3]).all()

def test_fRIM():
    """
        Test verifying correctness of the fuzzy RIM method combined with Triangular Fuzzy Number
        Reference value: Cables, E., Lamata, M. T., & Verdegay, J. L. (2017). FRIM—fuzzy reference ideal method in multicriteria decision making. In Soft computing applications for group decision-making and consensus modeling (pp. 305-317). Cham: Springer International Publishing.   
    """

    matrix = np.array([
        [[2.99, 3.29, 3.75], [0.17, 0.19, 0.21], [64, 67, 70], [6.9, 6.9, 6.9]],
        [[2.69, 3.27, 3.85], [0.18, 0.20, 0.22], [54, 57, 60], [5.8, 5.8, 5.8]],
        [[2.93, 3.04, 3.80], [0.28, 0.31, 0.34], [59, 62, 65], [6.3, 6.3, 6.3]],
        [[2.80, 3.24, 3.69], [0.23, 0.26, 0.29], [66, 69, 72], [6.8, 6.8, 6.8]],
        [[2.95, 3.14, 3.46], [0.22, 0.25, 0.28], [53, 56, 59], [6.0, 6.0, 6.0]],
        [[2.74, 2.96, 3.99], [0.33, 0.37, 0.40], [46, 49, 52], [6.4, 6.4, 6.4]],
        [[2.89, 3.08, 3.80], [0.18, 0.20, 0.22], [57, 60, 63], [6.6, 6.6, 6.6]],
        [[3.00, 3.19, 3.45], [0.23, 0.26, 0.29], [56, 59, 62], [6.4, 6.4, 6.4]],
    ], dtype=float)

    criteria_types = np.array([1, 1, 1, 1])
    weights = np.array([0.25, 0.25, 0.25, 0.25])

    lower_b = np.array([
        [2.69, 2.96, 3.45],
        [0.15, 0.16, 0.17],
        [0, 15, 35],
        [1, 1, 1],
    ])

    upper_b = np.array([
        [3.00, 3.29, 3.99],
        [0.55, 0.70, 0.80],
        [110, 135, 150],
        [9, 9, 9],
    ])

    lower_ref = np.array([
        [2.69, 2.96, 3.04],
        [0.16, 0.16, 0.17],
        [50, 52, 54],
        [8, 9, 9],
    ])

    upper_ref = np.array([
        [2.69, 2.96, 3.04],
        [0.20, 0.22, 0.26],
        [57, 60, 63],
        [8, 9, 9],
    ])
    f_rim = fRIM()
    calculated_result = f_rim(
        matrix, 
        weights,
        criteria_types, 
        lower_b,
        upper_b,
        lower_ref,
        upper_ref
    )
    rank = f_rim.rank()

    # Table 4 for acidity, waxes and oil tastings. The prices column of Table 4 cannot be reproduced with Eq. (5): the
    # published values imply a different denominator for every alternative (0.601 for M1, 0.593 for M5, 0.618 for
    # M6), while Eq. (5) gives dist(D, B) = 0.6076 for all of them.
    reference_normalized = np.array([
        [1.0000, 0.9042, 0.7620], [1.0000, 1.0000, 0.6218], [0.8199, 0.9726, 0.6858], [0.9274, 0.8768, 0.7494],
        [0.9486, 1.0000, 0.6474], [0.6974, 0.9172, 0.6986], [1.0000, 1.0000, 0.7240], [0.9274, 1.0000, 0.6986],
    ])
    normalized = np.asarray(f_rim.intermediate_results['Normalized matrix']['data'], dtype=float)
    np.testing.assert_allclose(normalized[:, 1:], reference_normalized, atol=0.001)

    # Table 6; the differences of the prices column change the indexes by up to 0.005
    reference_result = np.array([0.6487, 0.6301, 0.6365, 0.6686, 0.7194, 0.5775, 0.6676, 0.7166])
    np.testing.assert_allclose(calculated_result, reference_result, atol=0.005)
    assert (rank == [5, 7, 6, 3, 1, 8, 4, 2]).all()

def test_fRIM_default_reference_ideal():
    """
        Without lower_reference and upper_reference, the reference ideal is the upper bound of the range for benefit
        criteria and the lower bound for cost criteria, as in pymcdm's RIM. A range derived from the decision matrix is
        reported with a UserWarning, and without types the reference ideal cannot be derived.
    """

    matrix = np.array([
        [[3, 4, 5], [4, 5, 6], [8, 9, 9]],
        [[6, 7, 8], [4, 5, 6], [2, 3, 4]],
        [[3, 4, 5], [5, 6, 7], [6, 7, 8]],
        [[7, 8, 9], [2, 3, 4], [4, 5, 6]],
    ], dtype=float)
    weights = np.array([0.3, 0.3, 0.4])
    types = np.array([1, -1, 1])
    lower_bound = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=float)
    upper_bound = np.array([[10, 10, 10], [10, 10, 10], [10, 10, 10]], dtype=float)

    f_rim = fRIM()
    default_result = f_rim(matrix, weights, types, lower_bound, upper_bound)
    ideal = np.array([[10, 10, 10], [0, 0, 0], [10, 10, 10]], dtype=float)
    explicit_result = f_rim(matrix, weights, types, lower_bound, upper_bound, ideal, ideal)
    np.testing.assert_allclose(default_result, explicit_result)

    with pytest.warns(UserWarning, match="range of the criteria was derived from the decision matrix"):
        f_rim(matrix, weights, types)

    with pytest.raises(ValueError, match="needs the criteria types"):
        f_rim(matrix, weights, None, lower_bound, upper_bound)

def test_fSPOTIS():
    """
        Test verifying correctness of the fuzzy SPOTIS method combined with Triangular Fuzzy Number
        Reference value: Shekhovtsov, A., Paradowski, B., Więckowski, J., Kizielewicz, B., & Sałabun, W. (2022, December). Extension of the SPOTIS method for the rank reversal free decision-making under fuzzy environment. In 2022 IEEE 61st Conference on Decision and Control (CDC) (pp. 5595-5600). IEEE.

        Example 1: decision matrix from Table I and bounds and weights from Table II. The published weights sum to
        0.999, so the weight of Quality is 0.272 instead of 0.271. Smaller scores are better; Table IV gives
        0.50, 0.42 and 0.55 and the ranking A2 > A1 > A3. Adding A4 from Table V gives 0.38 for A4 and does not change
        the scores of A1-A3, with the ranking A4 > A2 > A1 > A3.
    """

    matrix = np.array([
        [[0.6, 0.8, 1.0], [0.6, 0.8, 1.0], [0.4, 0.6, 0.8], [0.2, 0.4, 0.6], [0.8, 1.0, 1.0]], 
        [[0.4, 0.6, 0.8], [0.6, 0.8, 1.0], [0.4, 0.6, 0.8], [0.8, 1.0, 1.0], [0.2, 0.4, 0.6]], 
        [[0.8, 1.0, 1.0], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0], [0.0, 0.2, 0.4], [0.0, 0.2, 0.4]] 
    ])

    weights = np.array([0.364, 0.272, 0.203, 0.093, 0.068])
    types = np.array([-1, 1, 1, 1, 1])
    bounds = np.array([[0.0, 1.0]] * 5)

    f_spotis = fSPOTIS()

    calculated_result = f_spotis(matrix, weights, types, bounds)
    np.testing.assert_allclose(calculated_result, [0.50, 0.42, 0.55], atol=0.005)
    assert (f_spotis.rank() == [2, 1, 3]).all()

    a4 = np.array([[[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0], [0.4, 0.6, 0.8]]])
    extended_result = f_spotis(np.concatenate([matrix, a4]), weights, types, bounds)
    np.testing.assert_allclose(extended_result[:3], calculated_result)
    np.testing.assert_allclose(extended_result[3], 0.38, atol=0.005)
    assert (f_spotis.rank() == [3, 2, 4, 1]).all()

def test_fSPOTIS_second_example():
    """
        Example 2 of Shekhovtsov et al. (2022): decision matrix from Table VI and bounds from Table VII, all criteria
        are benefit criteria. The crisp weights are the normalized centres of gravity of the fuzzy weights of Table VII
        (rounded there to 0.17, 0.40, 0.26 and 0.17). Table VIII gives the scores for A1-A4 and for A1-A5; the scores of
        A1-A4 are the same in both cases and the ranking is A4 > A2 > A1 > A3 > A5.
    """

    matrix = np.array([
        [[0, 2, 4], [4, 6, 8], [2, 4, 6], [8, 10, 10]],
        [[4, 6, 8], [2, 4, 6], [2, 4, 6], [6, 8, 10]],
        [[2, 4, 6], [4, 6, 8], [0, 2, 4], [8, 10, 10]],
        [[4, 6, 8], [6, 8, 10], [0, 0, 2], [4, 6, 8]],
        [[6, 8, 10], [0, 2, 4], [4, 6, 8], [2, 4, 6]],
    ], dtype=float)

    fuzzy_weights = np.array([[0.2, 0.4, 0.6], [0.8, 1.0, 1.0], [0.4, 0.6, 0.8], [0.2, 0.4, 0.6]])
    weights = fuzzy_weights.mean(axis=1) / fuzzy_weights.mean(axis=1).sum()
    types = np.array([1, 1, 1, 1])
    bounds = np.array([[0.0, 10.0]] * 4)

    f_spotis = fSPOTIS()

    four_alternatives = f_spotis(matrix[:4], weights, types, bounds)
    np.testing.assert_allclose(four_alternatives, [0.498, 0.490, 0.517, 0.390], atol=0.0005)
    assert (f_spotis.rank() == [3, 2, 4, 1]).all()

    five_alternatives = f_spotis(matrix, weights, types, bounds)
    np.testing.assert_allclose(five_alternatives, [0.498, 0.490, 0.517, 0.390, 0.561], atol=0.0005)
    assert (f_spotis.rank() == [3, 2, 4, 1, 5]).all()

def test_fTOPSIS():
    """
        Test verifying correctness of the fuzzy TOPSIS method combined with Triangular Fuzzy Number
        Reference value: Chen, C. T. (2000). Extensions of the TOPSIS for group decision-making under fuzzy environment. Fuzzy sets and systems, 114(1), 1-9.

        Fuzzy decision matrix and weights from Table 5, all criteria are benefit criteria. The steps are compared
        with Tables 6-8 (two decimals). Table 8 gives d* = 2.10 for A1 and 1.24 for A2, but the vertex distances of
        Table 7 to (1, 1, 1) sum to 1.94 and 1.26 (e.g. A1: 0.380 + 0.366 + 0.366 + 0.145 + 0.682); hence
        CC1 = 3.45 / (1.94 + 3.45) = 0.64 instead of 0.62. The ranking A2 > A3 > A1 does not change.
    """

    matrix = np.array([
        [[5.7, 7.7, 9.3], [5, 7, 9], [5.7, 7.7, 9], [8.33, 9.67, 10], [3, 5, 7]],
        [[6.3, 8.3, 9.7], [9, 10, 10], [8.3, 9.7, 10], [9, 10, 10], [7, 9, 10]],
        [[6.3, 8, 9], [7, 9, 10], [7, 9, 10], [7, 9, 10], [6.3, 8.3, 9.7]]
    ])

    weights = np.array([[0.7, 0.9, 1], [0.9, 1, 1],
                        [0.77, 0.93, 1], [0.9, 1, 1], [0.43, 0.63, 0.83]])

    types = np.array([1, 1, 1, 1, 1])

    f_topsis = fTOPSIS()

    calculated_result = f_topsis(matrix, weights, types)
    steps = f_topsis.intermediate_results

    table_6 = np.array([
        [(0.59, 0.79, 0.96), (0.5, 0.7, 0.9), (0.57, 0.77, 0.9), (0.83, 0.97, 1), (0.3, 0.5, 0.7)],
        [(0.65, 0.86, 1), (0.9, 1, 1), (0.83, 0.97, 1), (0.9, 1, 1), (0.7, 0.9, 1)],
        [(0.65, 0.82, 0.93), (0.7, 0.9, 1), (0.7, 0.9, 1), (0.7, 0.9, 1), (0.63, 0.83, 0.97)],
    ])
    table_7 = np.array([
        [(0.41, 0.71, 0.96), (0.45, 0.7, 0.9), (0.44, 0.72, 0.9), (0.75, 0.97, 1), (0.13, 0.32, 0.58)],
        [(0.46, 0.77, 1), (0.81, 1, 1), (0.64, 0.9, 1), (0.81, 1, 1), (0.3, 0.57, 0.83)],
        [(0.46, 0.74, 0.93), (0.63, 0.9, 1), (0.54, 0.84, 1), (0.63, 0.9, 1), (0.27, 0.52, 0.81)],
    ])
    np.testing.assert_allclose(steps['Normalized fuzzy decision matrix']['data'], table_6, atol=0.0051)
    # Table 7 multiplies the rounded Table 6, e.g. 0.65 * 0.7 = 0.455 -> 0.46 for A2/C1
    np.testing.assert_allclose(steps['Weighted normalized matrix']['data'], table_7, atol=0.006)
    np.testing.assert_allclose(steps['Fuzzy Positive Ideal Solution (FPIS)']['data'], np.ones((5, 3)))
    np.testing.assert_allclose(steps['Fuzzy Negative Ideal Solution (FNIS)']['data'], np.zeros((5, 3)))

    # Table 8 (d* of A1 and A2 corrected, see above)
    np.testing.assert_allclose(steps['Distance to FPIS']['data'], [1.94, 1.26, 1.59], atol=0.005)
    np.testing.assert_allclose(steps['Distance to FNIS']['data'], [3.45, 4.13, 3.85], atol=0.011)

    reference_result = np.array([0.64, 0.77, 0.71])
    np.testing.assert_allclose(calculated_result, reference_result, atol=0.005)
    assert (f_topsis.rank() == [3, 1, 2]).all()

def test_fVIKOR():
    """
        Test verifying correctness of the fuzzy VIKOR method combined with Triangular Fuzzy Number
        Reference value: Opricovic, S. (2007). A fuzzy compromise solution for multicriteria problems. International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems, 15(03), 363-380.

        Performance matrix from Table 1, v = 0.5625. The fuzzy and crisp S, R and Q are compared with Table 2 for the
        weights (1, 1.5, 4) and (1, 1, 1), and with Table 5 for the new weights of Table 4; the rankings with
        Tables 3 and 6. Table 2 prints R^r of A4 as 3.273; 4 * (4200 - 2914) / (4500 - 2914) = 3.243, which its
        crisp R = 1.487 also uses. S^l of A3 is 1.046 there and 1.048 here; the crisp S agrees.
    """

    types = np.array([1, -1, 1, 1, -1, -1, -1, 1])

    matrix = [
        [[3800, 4184.3, 4184.3], [4300, 5211.9, 5211.9], [4500, 5021.3, 5021.3], [
            5000, 5566.1, 5566.1], [4600, 5060.5, 5060.5], [4000, 4317.9, 4317.9]],
        [[2914.0, 2914.0, 3100], [3630.0, 3630.0, 3700], [3920.5, 3920.5, 4500], [
            3957.9, 3957.9, 4200], [3293.5, 3293.5, 3500], [2925.9, 2925.9, 3200]],
        [[350, 407.2, 440], [420, 501.7, 550], [480, 504.0, 510], [
            540, 559.5, 580], [500, 514.1, 520], [420, 432.8, 450]],
        [[250, 251.0, 260], [300, 308.3, 340], [275, 278.6, 280], [
            330, 335.3, 340], [270, 284.2, 300], [230, 239.3, 240]],
        [[195, 195, 195], [282, 282, 282], [12, 12, 12],
            [167, 167, 167], [69, 69, 69], [12, 12, 12]],
        [[244, 244, 244], [346, 346, 346], [56, 56, 56],
            [268, 268, 268], [90, 90, 90], [55, 55, 55]],
        [[15, 15, 15], [21, 21, 21], [3, 3, 3],
            [16, 16, 16], [7, 7, 7], [3, 3, 3]],
        [[2.4, 2.41, 2.5], [1.2, 1.41, 1.41], [4.3, 4.42, 4.45],
            [3.3, 3.36, 3.9], [4.0, 4.04, 4.2], [4.3, 4.36, 4.5]]
    ]

    weights = np.asarray([[1, 1.5, 4]]*4 + [[1, 1, 1]]*4)
    matrix = np.transpose(np.asarray(matrix), (1, 0, 2))

    f_vikor = fVIKOR()

    calculated_result = f_vikor(matrix, weights, types, v=0.5625)
    steps = f_vikor.intermediate_results

    # Table 2, rows l, m, r
    np.testing.assert_allclose(np.asarray(steps['Utility measure (S)']['data']).T, [
        [3.955, 3.956, 1.046, 2.105, 1.031, 1.425],
        [5.919, 5.635, 2.553, 3.337, 2.450, 3.225],
        [14.372, 13.087, 10.581, 7.977, 8.308, 11.112]], atol=0.0025)  # S^l of A3: 1.048 here
    np.testing.assert_allclose(np.asarray(steps['Regret measure (R)']['data']).T, [
        [0.678, 1.0, 0.517, 0.732, 0.273, 0.818],
        [1.174, 1.0, 0.952, 0.987, 0.697, 1.309],
        [4.0, 2.868, 4.0, 3.243, 2.545, 4.0]], atol=0.0011)
    np.testing.assert_allclose(np.asarray(steps['Compromise measure (Q)']['data']).T, [
        [-0.389, -0.351, -0.530, -0.460, -0.560, -0.479],
        [0.202, 0.170, 0.034, 0.071, 0.0, 0.105],
        [1.0, 0.813, 0.840, 0.642, 0.574, 0.863]], atol=0.0011)
    reference_result = np.array([
        [7.542, 7.078, 4.184, 4.189, 3.560, 4.747],
        [1.756, 1.467, 1.605, 1.487, 1.053, 1.859],
        [0.254, 0.200, 0.095, 0.081, 0.003, 0.148]
    ])
    np.testing.assert_allclose(calculated_result, reference_result, atol=0.0006)

    # Table 3
    ranks = f_vikor.rank()
    assert (ranks[0] == [6, 5, 2, 3, 1, 4]).all()
    assert (ranks[1] == [5, 2, 4, 3, 1, 6]).all()
    assert (ranks[2] == [6, 5, 3, 2, 1, 4]).all()

    # Tables 4-6: new weights
    new_weights = np.repeat(np.array([1.470, 2.0, 2.030, 1.387, 1.362, 0.734, 1.362, 0.416])[:, None], 3, axis=1)
    f_vikor = fVIKOR()
    calculated_result = f_vikor(matrix, new_weights, types, v=0.5625)
    steps = f_vikor.intermediate_results
    np.testing.assert_allclose(np.asarray(steps['Utility measure (S)']['data']).T, [
        [4.744, 4.100, 1.896, 2.485, 1.440, 2.252],
        [6.119, 5.886, 2.930, 3.753, 2.671, 3.390],
        [7.442, 7.836, 4.617, 5.026, 3.873, 4.489]], atol=0.0021)
    np.testing.assert_allclose(np.asarray(steps['Regret measure (R)']['data']).T, [
        [0.923, 1.362, 1.035, 1.082, 0.378, 1.135],
        [1.344, 1.362, 1.269, 1.316, 0.644, 1.211],
        [2.030, 1.412, 2.000, 1.622, 0.883, 1.412]], atol=0.0011)
    np.testing.assert_allclose(np.asarray(steps['Compromise measure (Q)']['data']).T, [
        [0.087, 0.147, -0.134, -0.069, -0.348, -0.076],
        [0.489, 0.473, 0.188, 0.273, 0.0, 0.213],
        [0.965, 0.836, 0.709, 0.645, 0.348, 0.542]], atol=0.0011)
    np.testing.assert_allclose(calculated_result, [
        [6.106, 5.927, 3.093, 3.754, 2.664, 3.380],
        [1.411, 1.375, 1.393, 1.334, 0.637, 1.242],
        [0.507, 0.482, 0.238, 0.280, 0.0, 0.223]], atol=0.0011)
    ranks = f_vikor.rank()
    assert (ranks[0] == [6, 5, 2, 4, 1, 3]).all()
    assert (ranks[1] == [6, 4, 5, 3, 1, 2]).all()
    assert (ranks[2] == [6, 5, 3, 4, 1, 2]).all()


def test_fVIKOR_mlava():
    """
        Test verifying correctness of the fuzzy VIKOR method combined with Triangular Fuzzy Number
        Reference value: Opricovic, S. (2011). Fuzzy VIKOR with an application to water resources planning. Expert Systems with Applications, 38(10), 12983-12990.

        Performance matrix from Table 1 (f1, f3 and f4 minimized), v = 0.625. Weights (1, 1, 1) give Tables 2 and 3,
        the new weights of Table 4 give Tables 5 and 6. A1 and A2 have the same R = 1 in Table 2; Table 3 lists A1
        before A2, here both share rank 5.5. The minus signs of Q^l are lost in the text layer of the PDF, so
        only the absolute values of Q^l are taken from the paper.
    """
    matrix = np.stack([
        [[38, 40.01, 48], [20, 21.06, 24], [24.58, 25.87, 29.75], [44.54, 46.89, 56.27], [33.33, 33.33, 43.33],
         [33.86, 33.86, 42.32]],
        [[3.26, 4.08, 4.08], [2.57, 2.87, 2.87], [2.82, 2.97, 2.97], [2.46, 2.73, 2.73], [2.25, 2.50, 2.62],
         [2.47, 2.74, 2.85]],
        [[43, 47, 48], [6, 6, 6], [38, 42, 50], [60, 62, 68], [6, 6, 6], [6, 6, 6]],
        [[10] * 3, [10] * 3, [1] * 3, [0] * 3, [2] * 3, [3] * 3],
    ], axis=1).astype(float)
    types = np.array([-1, 1, -1, -1])

    f_vikor = fVIKOR()
    calculated_result = f_vikor(matrix, np.ones((4, 3)), types, v=0.625)
    steps = f_vikor.intermediate_results
    np.testing.assert_allclose(np.asarray(steps['Utility measure (S)']['data']).T, [
        [1.535, 1.103, 0.791, 1.727, 0.807, 0.796],
        [2.184, 1.661, 1.420, 2.353, 1.402, 1.385],
        [2.897, 1.935, 1.767, 2.885, 1.843, 1.795]], atol=0.0011)
    np.testing.assert_allclose(np.asarray(steps['Regret measure (R)']['data']).T, [
        [1.0, 1.0, 0.516, 0.871, 0.350, 0.300],
        [1.0, 1.0, 0.607, 0.903, 0.863, 0.732],
        [1.0, 1.0, 0.710, 1.0, 1.0, 0.880]], atol=0.0011)
    np.testing.assert_allclose(np.asarray(steps['Compromise measure (Q)']['data']).T, [
        [0.087, -0.041, -0.393, 0.075, -0.478, -0.508],
        [0.448, 0.293, 0.010, 0.446, 0.142, 0.067],
        [1.0, 0.715, 0.509, 0.996, 0.687, 0.609]], atol=0.0011)
    np.testing.assert_allclose(calculated_result, [
        [2.200, 1.590, 1.349, 2.330, 1.363, 1.340],
        [1.0, 1.0, 0.610, 0.919, 0.769, 0.661],
        [0.495, 0.315, 0.034, 0.491, 0.124, 0.059]], atol=0.0011)
    ranks = f_vikor.rank()
    assert (ranks[0] == [5, 4, 2, 6, 3, 1]).all()
    assert (ranks[1] == [5.5, 5.5, 1, 4, 3, 2]).all()
    assert (ranks[2] == [6, 4, 1, 5, 3, 2]).all()

    new_weights = np.repeat(np.array([1.0, 0.757, 0.342, 0.551])[:, None], 3, axis=1)
    f_vikor = fVIKOR()
    calculated_result = f_vikor(matrix, new_weights, types, v=0.625)
    steps = f_vikor.intermediate_results
    np.testing.assert_allclose(np.asarray(steps['Utility measure (S)']['data']).T, [
        [0.802, 0.602, 0.368, 1.083, 0.632, 0.607],
        [1.300, 1.052, 0.845, 1.579, 1.102, 1.073],
        [1.894, 1.286, 1.088, 2.012, 1.510, 1.447]], atol=0.0011)
    np.testing.assert_allclose(np.asarray(steps['Regret measure (R)']['data']).T, [
        [0.551, 0.551, 0.176, 0.566, 0.265, 0.272],
        [0.551, 0.551, 0.459, 0.712, 0.653, 0.554],
        [0.772, 0.624, 0.521, 1.000, 0.757, 0.666]], atol=0.0011)
    np.testing.assert_allclose(np.asarray(steps['Compromise measure (Q)']['data']).T, [
        [-0.095, -0.171, -0.431, 0.019, -0.290, -0.296],
        [0.215, 0.121, 0.0, 0.394, 0.186, 0.130],
        [0.851, 0.553, 0.431, 1.000, 0.699, 0.633]], atol=0.0011)
    np.testing.assert_allclose(calculated_result, [
        [1.324, 0.998, 0.786, 1.563, 1.087, 1.050],
        [0.607, 0.570, 0.404, 0.748, 0.582, 0.512],
        [0.297, 0.156, 0.0, 0.452, 0.195, 0.149]], atol=0.0011)
    ranks = f_vikor.rank()
    assert (ranks[0] == [5, 2, 1, 6, 4, 3]).all()
    assert (ranks[1] == [5, 3, 1, 6, 4, 2]).all()
    assert (ranks[2] == [5, 3, 1, 6, 4, 2]).all()

def test_fWASPAS():
    """
        Test verifying correctness of the fuzzy WASPAS method combined with Triangular Fuzzy Number
        Reference value: Turskis, Z., Zavadskas, E. K., Antuchevičienė, J., & Kosareva, N. (2015). A hybrid model based on fuzzy AHP and fuzzy WASPAS for construction site selection. International Journal of Computers Communications & Control, 10(6), 873-888.

        Decision matrix and weights from Table 4, all attributes are benefit attributes. The steps are compared with
        Tables 5-8 (two decimals). The old test expected 0.87 for A3 instead of 0.80 and passed because of a loose
        tolerance.
    """

    # Table 4: rows are the attributes x1..x8, columns A1..A4
    matrix = np.array([
        [[0.5, 0.6, 0.7], [0.6, 0.7, 0.8], [0.6, 0.7, 0.8], [0.6, 0.7, 0.8]],
        [[0.6, 0.7, 0.8], [0.6, 0.7, 0.8], [0.8, 0.9, 1.0], [0.5, 0.6, 0.7]],
        [[0.8, 0.9, 1.0], [0.5, 0.6, 0.7], [0.6, 0.7, 0.8], [0.6, 0.7, 0.8]],
        [[0.5, 0.6, 0.7], [0.6, 0.7, 0.8], [0.5, 0.6, 0.7], [0.4, 0.5, 0.6]],
        [[0.8, 0.9, 1.0], [0.7, 0.8, 0.9], [0.6, 0.7, 0.8], [0.5, 0.6, 0.7]],
        [[0.5, 0.6, 0.7], [0.8, 0.9, 1.0], [0.6, 0.7, 0.8], [0.8, 0.9, 1.0]],
        [[0.4, 0.5, 0.6], [0.5, 0.6, 0.7], [0.8, 0.9, 1.0], [0.7, 0.8, 0.9]],
        [[0.5, 0.6, 0.7], [0.4, 0.5, 0.6], [0.4, 0.5, 0.6], [0.5, 0.6, 0.7]],
    ]).transpose(1, 0, 2)

    weights = np.array([
        [0.21, 0.28, 0.35],
        [0.16, 0.20, 0.23],
        [0.14, 0.16, 0.17],
        [0.09, 0.12, 0.17],
        [0.07, 0.08, 0.12],
        [0.05, 0.06, 0.09],
        [0.03, 0.05, 0.07],
        [0.01, 0.03, 0.06]
    ])
    types = np.array([1, 1, 1, 1, 1, 1, 1, 1])

    f_waspas = fWASPAS()

    calculated_result = f_waspas(matrix, weights, types)
    steps = f_waspas.intermediate_results

    table_5 = np.array([
        [(0.63, 0.75, 0.88), (0.75, 0.88, 1.00), (0.75, 0.88, 1.00), (0.75, 0.88, 1.00)],
        [(0.60, 0.70, 0.80), (0.60, 0.70, 0.80), (0.80, 0.90, 1.00), (0.50, 0.60, 0.70)],
        [(0.80, 0.90, 1.00), (0.50, 0.60, 0.70), (0.60, 0.70, 0.80), (0.60, 0.70, 0.80)],
        [(0.63, 0.75, 0.88), (0.75, 0.88, 1.00), (0.63, 0.75, 0.88), (0.50, 0.63, 0.75)],
        [(0.80, 0.90, 1.00), (0.70, 0.80, 0.90), (0.60, 0.70, 0.80), (0.50, 0.60, 0.70)],
        [(0.50, 0.60, 0.70), (0.80, 0.90, 1.00), (0.60, 0.70, 0.80), (0.80, 0.90, 1.00)],
        [(0.40, 0.50, 0.60), (0.50, 0.60, 0.70), (0.80, 0.90, 1.00), (0.70, 0.80, 0.90)],
        [(0.71, 0.86, 1.00), (0.57, 0.71, 0.86), (0.57, 0.71, 0.86), (0.71, 0.86, 1.00)],
    ]).transpose(1, 0, 2)
    table_6 = np.array([
        [(0.13, 0.21, 0.31), (0.16, 0.25, 0.35), (0.16, 0.25, 0.35), (0.16, 0.25, 0.35)],
        [(0.10, 0.14, 0.18), (0.10, 0.14, 0.18), (0.13, 0.18, 0.23), (0.08, 0.12, 0.16)],
        [(0.11, 0.14, 0.17), (0.07, 0.10, 0.12), (0.08, 0.11, 0.14), (0.08, 0.11, 0.14)],
        [(0.06, 0.09, 0.15), (0.07, 0.11, 0.17), (0.06, 0.09, 0.15), (0.05, 0.08, 0.13)],
        [(0.06, 0.07, 0.12), (0.05, 0.06, 0.11), (0.04, 0.06, 0.10), (0.04, 0.05, 0.08)],
        [(0.03, 0.04, 0.06), (0.04, 0.05, 0.09), (0.03, 0.04, 0.07), (0.04, 0.05, 0.09)],
        [(0.01, 0.03, 0.04), (0.02, 0.03, 0.05), (0.02, 0.05, 0.07), (0.02, 0.04, 0.06)],
        [(0.01, 0.03, 0.06), (0.01, 0.02, 0.05), (0.01, 0.02, 0.05), (0.01, 0.03, 0.06)],
    ]).transpose(1, 0, 2)
    table_7 = np.array([
        [(0.85, 0.92, 0.97), (0.90, 0.96, 1.00), (0.90, 0.96, 1.00), (0.90, 0.96, 1.00)],
        [(0.89, 0.93, 0.96), (0.89, 0.93, 0.96), (0.95, 0.98, 1.00), (0.85, 0.90, 0.94)],
        [(0.96, 0.98, 1.00), (0.89, 0.92, 0.95), (0.92, 0.94, 0.97), (0.92, 0.94, 0.97)],
        [(0.92, 0.97, 0.99), (0.95, 0.98, 1.00), (0.92, 0.97, 0.99), (0.89, 0.95, 0.97)],
        [(0.97, 0.99, 1.00), (0.96, 0.98, 0.99), (0.94, 0.97, 0.98), (0.92, 0.96, 0.98)],
        [(0.94, 0.97, 0.98), (0.98, 0.99, 1.00), (0.96, 0.98, 0.99), (0.98, 0.99, 1.00)],
        [(0.94, 0.97, 0.98), (0.95, 0.97, 0.99), (0.98, 0.99, 1.00), (0.98, 0.99, 1.00)],
        [(0.98, 1.00, 1.00), (0.97, 0.99, 1.00), (0.97, 0.99, 1.00), (0.98, 1.00, 1.00)],
    ]).transpose(1, 0, 2)
    # 0.625 and 0.875 are printed as 0.63 and 0.88, 0.025 as 0.03
    np.testing.assert_allclose(steps['Normalized matrix']['data'], table_5, atol=0.0051)
    np.testing.assert_allclose(steps['WSM weighted matrix']['data'], table_6, atol=0.0051)
    np.testing.assert_allclose(steps['WPM weighted matrix']['data'], table_7, atol=0.0051)

    # Table 8
    np.testing.assert_allclose(steps['WSM scores (Q)']['data'], [0.78, 0.79, 0.82, 0.75], atol=0.0051)
    np.testing.assert_allclose(steps['WPM scores (P)']['data'], [0.74, 0.75, 0.79, 0.71], atol=0.0051)
    np.testing.assert_allclose(steps['Adaptive coefficient (d)']['data'], [0.49], atol=0.0051)
    np.testing.assert_allclose(calculated_result, [0.76, 0.77, 0.80, 0.73], atol=0.0051)
    assert (f_waspas.rank() == [3, 2, 1, 4]).all()

def test_fWPM():
    """
        Test verifying correctness of the fuzzy WPM method combined with Triangular Fuzzy Number
        Reference value: Triantaphyllou, E., & Lin, C. T. (1996). Development and evaluation of five fuzzy multiattribute decision-making methods. international Journal of Approximate reasoning, 14(4), 281-310.
    """

    matrix = np.array([
        [[3, 4, 5], [5, 6, 7], [5, 6, 7], [2, 3, 4]],
        [[6, 7, 8], [5, 6, 7], [0.5, 1, 2], [4, 5, 6]],
        [[4, 5, 6], [3, 4, 5], [7, 8, 9], [6, 7, 8]],
    ])

    weights = np.array([
        [0.13, 0.2, 0.31], [0.08, 0.15, 0.25], [0.29, 0.40, 0.56], [0.17, 0.25, 0.38]
    ])

    f_wpm = fWPM()

    f_wpm(matrix, weights)

    # Example 5-2: the products of the alternatives. The modal values agree with the paper; the lower and upper
    # values of the paper differ from the products of the lower and upper values by up to 0.027, e.g. 1.473 instead
    # of 6^0.13 * 5^0.08 * 0.5^0.29 * 4^0.17 = 1.486 for A2.
    products = np.asarray(f_wpm.intermediate_results['Weighted products']['data'], dtype=float)
    np.testing.assert_allclose(products[:, 1], [4.652, 2.887, 6.348], atol=0.0005)
    np.testing.assert_allclose(products, [[2.355, 4.652, 13.516], [1.473, 2.887, 9.008], [3.099, 6.348, 19.649]], atol=0.03)
    # A3 is the best alternative, followed by A1
    assert (f_wpm.rank() == [2, 3, 1]).all()

def test_fWSM():
    """
        Test verifying correctness of the fuzzy WSM method combined with Triangular Fuzzy Number
        Reference value: Triantaphyllou, E., & Lin, C. T. (1996). Development and evaluation of five fuzzy multiattribute decision-making methods. international Journal of Approximate reasoning, 14(4), 281-310.
    """

    matrix = np.array([
        [[3, 4, 5], [5, 6, 7], [5, 6, 7], [2, 3, 4]],
        [[6, 7, 8], [5, 6, 7], [0.5, 1, 2], [4, 5, 6]],
        [[4, 5, 6], [3, 4, 5], [7, 8, 9], [6, 7, 8]],
    ])

    weights = np.array([
        [0.13, 0.2, 0.31], [0.08, 0.15, 0.25], [0.29, 0.40, 0.56], [0.17, 0.25, 0.38]
    ])

    f_wsm = fWSM()

    f_wsm(matrix, weights)

    # Example 5-1: the fuzzy priority scores. The modal values agree with the paper; the lower and upper values of the
    # paper differ from the sums of products of the lower and upper values by up to 0.026, e.g. 1.979 instead of
    # 0.13 * 6 + 0.08 * 5 + 0.29 * 0.5 + 0.17 * 4 = 2.005 for A2.
    sums = np.asarray(f_wsm.intermediate_results['Weighted sums']['data'], dtype=float)
    np.testing.assert_allclose(sums[:, 1], [4.850, 3.950, 6.550], atol=0.0005)
    np.testing.assert_allclose(sums, [[2.583, 4.850, 8.750], [1.979, 3.950, 7.625], [3.792, 6.550, 11.188]], atol=0.03)
    np.testing.assert_allclose(sums[1], [2.005, 3.950, 7.630])
    # A3 is the best alternative, followed by A1
    assert (f_wsm.rank() == [2, 3, 1]).all()

@pytest.mark.parametrize("method", [fWSM, fWPM])
def test_weighted_models_reject_cost_criteria_without_normalization(method):
    """
        Without normalization fWSM and fWPM aggregate raw values, so a cost criterion would be treated as a benefit
        criterion. Cost criteria have to be rejected unless a normalization that uses the types is given.
    """

    matrix = np.array([
        [[3, 4, 5], [5, 6, 7]],
        [[6, 7, 8], [1, 2, 3]],
    ])
    weights = np.array([0.5, 0.5])
    types = np.array([1, -1])

    with pytest.raises(ValueError, match="treats every criterion as a benefit criterion"):
        method()(matrix, weights, types)

    preferences = method(normalization=minmax_normalization)(matrix, weights, types)
    assert preferences.shape == (2,)
