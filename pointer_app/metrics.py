"""
metrics.py

Utilities to evaluate LLM JSON outputs when preds/labels are ID sequences
or raw logits.

Metrics:
- json_valid_rate: fraction of predictions that are valid JSON
- exact_match_rate: fraction where pred JSON == target JSON
- avg_key_precision / avg_key_recall / avg_key_f1
- avg_value_precision / avg_value_recall / avg_value_f1
"""

import json
from typing import Any, Dict, List, Union, Tuple
import ast
import numpy as np
import torch
from transformers import PreTrainedTokenizerBase

# ---------- Types ----------

JsonLike = Union[Dict[str, Any], List[Any], str, int, float, bool, None]


# ---------- JSON helper functions ----------

def _try_load_json(x: Union[str, JsonLike]) -> Tuple[bool, JsonLike]:
    """
    Try to parse x as JSON if it's a string.
    Also supports Python-literal dict strings via ast.literal_eval.
    Returns: (is_valid, parsed_obj or None)
    """
    if not isinstance(x, str):
        # Already a parsed JSON-like object
        return True, x

    # 1) Try strict JSON
    try:
        return True, json.loads(x)
    except Exception:
        pass

    # 2) Try Python literal (e.g. "{'company': '...'}")
    try:
        obj = ast.literal_eval(x)
        return True, obj
    except Exception:
        # Still not parseable
        return False, None


def _normalize_value(v: Any) -> Any:
    """
    Simple normalization for robust value comparison.
    Extend if you want more tolerant comparisons (e.g. numeric tolerances).
    """
    if isinstance(v, str):
        return v.strip()
    return v


def _dict_key_value_metrics(pred: Dict[str, Any], tgt: Dict[str, Any]) -> Dict[str, float]:
    """
    Compute key/value precision/recall/F1 for *flat* dicts.
    If you need nested comparison, you can extend this with flattening.
    """
    pred_keys = set(pred.keys())
    tgt_keys = set(tgt.keys())

    # If both empty, everything is perfect
    if not pred_keys and not tgt_keys:
        return {
            "key_precision": 1.0,
            "key_recall": 1.0,
            "key_f1": 1.0,
            "value_precision": 1.0,
            "value_recall": 1.0,
            "value_f1": 1.0,
        }

    key_intersection = pred_keys & tgt_keys
    key_precision = len(key_intersection) / len(pred_keys) if pred_keys else 0.0
    key_recall = len(key_intersection) / len(tgt_keys) if tgt_keys else 0.0
    key_f1 = (
        2 * key_precision * key_recall / (key_precision + key_recall)
        if (key_precision + key_recall) > 0
        else 0.0
    )

    # Value match only on keys that exist in both
    correct_values = 0
    for k in key_intersection:
        if _normalize_value(pred[k]) == _normalize_value(tgt[k]):
            correct_values += 1

    value_precision = correct_values / len(pred_keys) if pred_keys else 0.0
    value_recall = correct_values / len(tgt_keys) if tgt_keys else 0.0
    value_f1 = (
        2 * value_precision * value_recall / (value_precision + value_recall)
        if (value_precision + value_recall) > 0
        else 0.0
    )

    return {
        "key_precision": key_precision,
        "key_recall": key_recall,
        "key_f1": key_f1,
        "value_precision": value_precision,
        "value_recall": value_recall,
        "value_f1": value_f1,
    }


def evaluate_json_predictions(
    preds: List[Union[str, JsonLike]],
    targets: List[Union[str, JsonLike]],
) -> Dict[str, float]:
    """
    Evaluate a batch of JSON predictions vs JSON targets (strings or Python dicts).

    Returns:
      - json_valid_rate
      - exact_match_rate
      - avg_key_precision / avg_key_recall / avg_key_f1
      - avg_value_precision / avg_value_recall / avg_value_f1
    """
    assert len(preds) == len(targets), "preds and targets must have the same length"

    n = len(preds)
    if n == 0:
        return {
            "json_valid_rate": 0.0,
            "exact_match_rate": 0.0,
            "avg_key_precision": 0.0,
            "avg_key_recall": 0.0,
            "avg_key_f1": 0.0,
            "avg_value_precision": 0.0,
            "avg_value_recall": 0.0,
            "avg_value_f1": 0.0,
        }

    valid_count = 0
    exact_match_count = 0

    key_prec_sum = key_rec_sum = key_f1_sum = 0.0
    val_prec_sum = val_rec_sum = val_f1_sum = 0.0
    dict_pairs_count = 0

    for pred_raw, tgt_raw in zip(preds, targets):
        tgt_ok, tgt = _try_load_json(tgt_raw)
        if not tgt_ok:
            # Usually targets come from dataset and should be valid JSON
            raise ValueError(f"Target is not valid JSON: {tgt_raw!r}")
        
        # print("pred_raw", pred_raw)

        pred_ok, pred = _try_load_json(pred_raw)
        # print("pred", pred)
        # print("tgt", tgt)


        if pred_ok:
            valid_count += 1

            # Strict equality (structure + values)
            if pred == tgt:
                exact_match_count += 1

            # Key/value metrics only if both are dicts
            if isinstance(pred, dict) and isinstance(tgt, dict):
                dict_pairs_count += 1
                m = _dict_key_value_metrics(pred, tgt)
                key_prec_sum += m["key_precision"]
                key_rec_sum += m["key_recall"]
                key_f1_sum += m["key_f1"]
                val_prec_sum += m["value_precision"]
                val_rec_sum += m["value_recall"]
                val_f1_sum += m["value_f1"]

    metrics: Dict[str, float] = {
        "json_valid_rate": valid_count / n,
        "exact_match_rate": exact_match_count / n,
    }

    if dict_pairs_count > 0:
        metrics.update(
            {
                "avg_key_precision": key_prec_sum / dict_pairs_count,
                "avg_key_recall": key_rec_sum / dict_pairs_count,
                "avg_key_f1": key_f1_sum / dict_pairs_count,
                "avg_value_precision": val_prec_sum / dict_pairs_count,
                "avg_value_recall": val_rec_sum / dict_pairs_count,
                "avg_value_f1": val_f1_sum / dict_pairs_count,
            }
        )
    else:
        metrics.update(
            {
                "avg_key_precision": 0.0,
                "avg_key_recall": 0.0,
                "avg_key_f1": 0.0,
                "avg_value_precision": 0.0,
                "avg_value_recall": 0.0,
                "avg_value_f1": 0.0,
            }
        )

    return metrics


# ---------- ID → text decoding ----------

def ids_to_text(
    pred_ids: np.ndarray,
    label_ids: np.ndarray,
    tokenizer: PreTrainedTokenizerBase,
) -> Tuple[List[str], List[str]]:
    """
    Convert ID sequences (predictions, labels) to strings.
    Assumes labels use -100 as ignore_index (HF default).
    Also sanitizes any invalid token IDs to pad_id to avoid OverflowError.
    """
    # Ensure numpy arrays
    if isinstance(pred_ids, torch.Tensor):
        pred_ids = pred_ids.detach().cpu().numpy()
    if isinstance(label_ids, torch.Tensor):
        label_ids = label_ids.detach().cpu().numpy()

    pred_ids = np.asarray(pred_ids)
    label_ids = np.asarray(label_ids)

    # We expect [batch, seq_len]
    if pred_ids.ndim != 2:
        raise ValueError(f"pred_ids must be 2D [batch, seq_len], got shape {pred_ids.shape}")
    if label_ids.ndim != 2:
        raise ValueError(f"label_ids must be 2D [batch, seq_len], got shape {label_ids.shape}")

    # Force integer type
    pred_ids = pred_ids.astype(np.int64)
    label_ids = label_ids.astype(np.int64)

    ignore_index = -100

    # Choose a safe pad token id
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    vocab_size = getattr(tokenizer, "vocab_size", None)
    if vocab_size is None or vocab_size <= 0:
        # Fallback: best-effort based on observed IDs
        vocab_size = int(max(pred_ids.max(initial=0), label_ids.max(initial=0)) + 1)

    # Sanitize label_ids: replace ignore_index and invalid ids with pad_id
    cleaned_labels = []
    for seq in label_ids.tolist():
        cleaned_seq = []
        for tok in seq:
            if tok == ignore_index or tok < 0 or tok >= vocab_size:
                cleaned_seq.append(pad_id)
            else:
                cleaned_seq.append(tok)
        cleaned_labels.append(cleaned_seq)

    # Sanitize pred_ids: any invalid -> pad_id
    pred_ids_list = []
    for seq in pred_ids.tolist():
        cleaned_seq = []
        for tok in seq:
            if tok < 0 or tok >= vocab_size:
                cleaned_seq.append(pad_id)
            else:
                cleaned_seq.append(tok)
        pred_ids_list.append(cleaned_seq)

    preds_text = tokenizer.batch_decode(pred_ids_list, skip_special_tokens=True)
    labels_text = tokenizer.batch_decode(cleaned_labels, skip_special_tokens=True)

    preds_text = [s.strip() for s in preds_text]
    labels_text = [s.strip() for s in labels_text]

    return preds_text, labels_text


# ---------- Hooks for HuggingFace Trainer ----------

def preprocess_logits_for_metrics(logits, labels):
    """
    Reduce logits to token IDs to save memory when computing metrics.

    - logits: (batch, seq_len, vocab_size) or (tuple, ...) if model returns extra stuff.
    Returns:
      (batch, seq_len) tensor of predicted token IDs.
    """
    if isinstance(logits, tuple):
        logits = logits[0]  # ignore past_key_values, etc.
    # argmax over vocab dimension
    return torch.argmax(logits, dim=-1)


from transformers.trainer_utils import EvalPrediction

def make_json_compute_metrics(tokenizer, question_token_count):

    def compute_metrics(eval_pred: EvalPrediction):
        # EvalPrediction gives (predictions, label_ids)
        predictions = eval_pred.predictions
        label_ids = eval_pred.label_ids

        # Convert tensors → numpy
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu().numpy()
        if isinstance(label_ids, torch.Tensor):
            label_ids = label_ids.detach().cpu().numpy()

        predictions = np.asarray(predictions)
        label_ids = np.asarray(label_ids)
        # token_count = 128
        
        predictions = predictions[:, question_token_count:]
        label_ids = label_ids[:, question_token_count:]

        # ----------- TOKEN ACCURACY METRIC -----------
        # If predictions are logits: [batch, seq_len, vocab]
        if predictions.ndim == 3:
            pred_ids = predictions.argmax(axis=-1)
        else:
            pred_ids = predictions

        # mask for valid labels
        mask = label_ids != -100
        correct_mask = (pred_ids == label_ids) & mask

        token_accuracy = float(correct_mask.sum() / mask.sum())

        # ----------- JSON METRICS -----------
        preds_text, labels_text = ids_to_text(pred_ids, label_ids, tokenizer)

        print("preds_text", preds_text[0])
        print("labels_text", labels_text[0])


        # preds_text = [pred.split("Assistant: ")[1] for pred in preds_text]
        # labels_text = [label.split("Assistant: ")[1] for label in labels_text]
        json_metrics = evaluate_json_predictions(preds_text, labels_text)

        # Merge metrics
        return {
            "token_accuracy": token_accuracy,
            **json_metrics
        }

    return compute_metrics


# if __name__ == "__main__":
#     predited = ['{"User: What is the company name? Assistant": "The company name is Apple."}']
#     target = ['{"User: What is the company name? Assistant": "Apple"}']
#     print(evaluate_json_predictions(predited, target))