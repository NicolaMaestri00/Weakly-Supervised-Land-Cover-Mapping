import typing
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch


def hierarchies_mapper_generator(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, int]]:
    """
    Args:
        df: DataFrame with columns LEVEL_1, LEVEL_2, LEVEL_3, LABEL1, LABEL2, LABEL3, CLASS_CODE
    Returns:
        tuple: (remapped_df, class_names_dict, n_classes_dict)
            - remapped_df: DataFrame with original and remapped class labels
            - class_names_dict: Class names for each hierarchy level
            - n_classes_dict: Number of classes at each hierarchy level
    """

    df_ordered = (
        df.copy().sort_values(by=["LEVEL_1", "LEVEL_2", "LEVEL_3"]).reset_index()
    )
    coarse_classes = df_ordered["LEVEL_1"].unique()
    inter_classes = df_ordered["LEVEL_2"].unique()
    fine_classes = df_ordered["LEVEL_3"].unique()
    class_names = {
        "coarse": df_ordered["LABEL1"].unique(),
        "inter": df_ordered["LABEL2"].unique(),
        "fine": df_ordered["LABEL3"].unique(),
    }
    n_classes = {
        "coarse": len(coarse_classes),
        "inter": len(inter_classes),
        "fine": len(fine_classes),
    }

    gridcode_to_l1 = dict(zip(coarse_classes, np.arange(n_classes["coarse"])))
    gridcode_to_l2 = dict(zip(inter_classes, np.arange(n_classes["inter"])))
    gridcode_to_l3 = dict(zip(fine_classes, np.arange(n_classes["fine"])))
    new_df = pd.DataFrame()
    new_df["original"] = df_ordered["CLASS_CODE"]
    new_df["LEVEL_1"] = df_ordered["LEVEL_1"].replace(gridcode_to_l1)
    new_df["LEVEL_2"] = df_ordered["LEVEL_2"].replace(gridcode_to_l2)
    new_df["LEVEL_3"] = df_ordered["LEVEL_3"].replace(gridcode_to_l3)
    return new_df, class_names, n_classes


def t_mat_generator(
    hrlc_n_classes: typing.Dict,
    wc_n_classes: typing.Dict,
    bm_n_classes: typing.Dict,
    df: pd.DataFrame,
    non_zeros: float = 0.05,
) -> list[torch.Tensor] | typing.Any:
    """
    Returns:
    - Ts_HRLC   transition matrices between coarse, inter, fine classes for HRLC
    - Ts_WC     transition matrices between coarse, inter, fine classes for WC
    - Ts_BM     transition matrices between coarse, inter, fine classes for BM
    - Ts_CH     transition matrices between coarse, inter, fine classes for CH
    """
    df_copy = df.copy()
    if (df["LEVEL_3"] == 255).any():
        df_copy = df_copy[:-1]

    # HRLC Transition Matrices
    TMi = (
        np.ones((hrlc_n_classes["coarse"], hrlc_n_classes["inter"]), dtype=np.float16)
        * non_zeros
    )
    Tim = (
        np.ones((hrlc_n_classes["inter"], hrlc_n_classes["fine"]), dtype=np.float16)
        * non_zeros
    )
    TMm = (
        np.ones((hrlc_n_classes["coarse"], hrlc_n_classes["fine"]), dtype=np.float16)
        * non_zeros
    )
    Ts_HRLC = [
        torch.as_tensor(TMi).cuda(),
        torch.as_tensor(Tim).cuda(),
        torch.as_tensor(TMm).cuda(),
    ]

    # WorldCover Transition Matrix
    TMi = (
        np.ones((wc_n_classes["coarse"], wc_n_classes["inter"]), dtype=np.float16)
        * non_zeros
    )
    Tim = (
        np.ones((wc_n_classes["inter"], wc_n_classes["fine"]), dtype=np.float16)
        * non_zeros
    )
    TMm = (
        np.ones((wc_n_classes["coarse"], wc_n_classes["fine"]), dtype=np.float16)
        * non_zeros
    )
    Ts_WC = [
        torch.as_tensor(TMi).cuda(),
        torch.as_tensor(Tim).cuda(),
        torch.as_tensor(TMm).cuda(),
    ]

    # BioMass Transition Matrix
    TMi = (
        np.ones((bm_n_classes["coarse"], bm_n_classes["inter"]), dtype=np.float16)
        * non_zeros
    )
    Tim = (
        np.ones((bm_n_classes["inter"], bm_n_classes["fine"]), dtype=np.float16)
        * non_zeros
    )
    TMm = (
        np.ones((bm_n_classes["coarse"], bm_n_classes["fine"]), dtype=np.float16)
        * non_zeros
    )
    Ts_BM = [
        torch.as_tensor(TMi).cuda(),
        torch.as_tensor(Tim).cuda(),
        torch.as_tensor(TMm).cuda(),
    ]

    # HRLC - WorldCover Alignment Matrices
    TCC = np.ones((hrlc_n_classes["coarse"], wc_n_classes["coarse"]), dtype=np.float16) * non_zeros
    TII = np.ones((hrlc_n_classes["inter"], wc_n_classes["inter"]), dtype=np.float16) * non_zeros
    TFF = np.ones((hrlc_n_classes["fine"], wc_n_classes["fine"]), dtype=np.float16) * non_zeros

    A_HRLC_WC = [
        torch.as_tensor(TCC).cuda(),
        torch.as_tensor(TII).cuda(),
        torch.as_tensor(TFF).cuda(),
    ]

    # HRLC - BM Alignment Matrices
    TCC = np.ones((hrlc_n_classes["coarse"], bm_n_classes["coarse"]), dtype=np.float16) * non_zeros
    TII = np.ones((hrlc_n_classes["inter"], bm_n_classes["inter"]), dtype=np.float16) * non_zeros
    TFF = np.ones((hrlc_n_classes["fine"], bm_n_classes["fine"]), dtype=np.float16) * non_zeros

    A_HRLC_BM = [
        torch.as_tensor(TCC).cuda(),
        torch.as_tensor(TII).cuda(),
        torch.as_tensor(TFF).cuda(),
    ]

    # WC - BM Alignment Matrices
    TCC = np.ones((wc_n_classes["coarse"], bm_n_classes["coarse"]), dtype=np.float16) * non_zeros
    TII = np.ones((wc_n_classes["inter"], bm_n_classes["inter"]), dtype=np.float16) * non_zeros
    TFF = np.ones((wc_n_classes["fine"], bm_n_classes["fine"]), dtype=np.float16) * non_zeros

    A_WC_BM = [
        torch.as_tensor(TCC).cuda(),
        torch.as_tensor(TII).cuda(),
        torch.as_tensor(TFF).cuda(),
    ]

    # Canopy Transition Alignment Matrices
    T_HRLC_CH = np.ones((hrlc_n_classes["fine"], 1), dtype=np.float16) * non_zeros
    T_WC_CH = np.ones((wc_n_classes["fine"], 1), dtype=np.float16) * non_zeros
    T_BM_CH = np.ones((bm_n_classes["fine"], 1), dtype=np.float16) * non_zeros
    A_CH = [torch.as_tensor(T_HRLC_CH).cuda(), torch.as_tensor(T_WC_CH).cuda(), torch.as_tensor(T_BM_CH).cuda()]

    return Ts_HRLC, Ts_WC, Ts_BM, A_HRLC_WC, A_HRLC_BM, A_WC_BM, A_CH


def class_wise_split(
    gt_prova: np.ndarray,
    p_sets: list[float],
    weight: str = "all",
    max_samples: int | None = None,
) -> tuple[np.ndarray, ...]:
    """
    Splits a dataset into training, validation and test sets based on class labels in a ground truth array.
    The function assigns samples to different sets according to the provided class-wise split probabilities.

    Args:
    - gt_prova: np.ndarray [Ground truth array with shape (H, W, h, w)]
    - p_sets: list or np.ndarray [Probabilities for assigning samples to training, validation and test sets]
    - weight: str ["all" considers all samples, "undersample" applies undersampling]
    - max_samples: int or None [Max number of samples per class. Used only when `weight` is set to "undersample" and not `None`]

    Returns:
    - train_indices, val_indices, test_indices

    Notes:
    - The function reshapes the ground truth array to calculate the mode (most frequent class label) for each patch.
    - The dataset is split based on the class-wise distribution of these modes, with random assignments to training, validation, and test sets using the provided probabilities in `p_sets`.
    - If `max_samples` is specified and `weight` is "undersample", the function ensures that no more than the specified number of samples per class are used in the splits.
    - If `weight` is set to "all", the split is done without any sampling constraints, and all samples are used.
    - If the ground truth contains the class label `255`, it is excluded from the splits.
    """

    rsp_v = gt_prova.reshape(gt_prova.shape[0] * gt_prova.shape[1], -1)
    value_range = np.arange(rsp_v.max() + 1)
    counts = np.apply_along_axis(
        lambda x: np.bincount(x, minlength=value_range.size), axis=1, arr=rsp_v
    )
    modes = np.argmax(counts, axis=1)

    train_indices = []
    test_indices = []
    val_indices = []
    labels = np.unique(modes)
    if 255 in labels:
        labels = np.delete(labels, -1)
    for l in labels:
        indices_label = np.where(modes == l)[0]
        assigned_set = np.random.choice(len(p_sets), len(indices_label), p=p_sets)
        match weight:
            case "all":
                idx = [assigned_set == i for i in range(len(p_sets))]
            case "undersample":
                if max_samples is None:
                    raise ValueError(
                        "max_samples cannot be None for weight=undersample."
                    )
                n_samples_set = (
                    np.array(p_sets) * min(max_samples, len(indices_label))
                ).astype(np.int32)
                idx = [
                    np.random.choice(
                        np.where(assigned_set == i)[0],
                        size=min(n_samples_set[i], np.sum(assigned_set == i)),
                        replace=False,
                    )
                    for i in range(len(p_sets))
                ]

        train_indices.append(indices_label[idx[0]])
        val_indices.append(indices_label[idx[1]])
        test_indices.append(indices_label[idx[2]])

    train_indices = np.concatenate(train_indices)
    test_indices = np.concatenate(test_indices)
    val_indices = np.concatenate(val_indices)

    return train_indices, val_indices, test_indices
