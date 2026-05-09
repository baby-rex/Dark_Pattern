import torch
import os
import re
from typing import List, Dict, Any
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from captum.attr import LayerIntegratedGradients

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_out")

tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()


LABEL_EXPLANATIONS = {
    "Scarcity": "The text suggests limited availability, time pressure, or stock shortage, which can pressure users into faster decisions.",
    "Social Proof": "The text uses other users' activity, popularity, reviews, or demand signals to influence the user's decision.",
    "Forced Action": "The text suggests the user must take an action, accept a condition, or proceed through a required step to continue.",
    "Interface Interference": "The text may steer attention, frame choices unevenly, or make one option appear more attractive than alternatives.",
    "Obstruction": "The text may make cancellation, refusal, account changes, or opting out harder than necessary.",
    "Sneaking": "The text may hide or downplay extra costs, subscriptions, data sharing, or consequences that users may not expect.",
    "None": "The text does not strongly match the dark-pattern categories known to this model.",
}


LABEL_KEYWORD_HINTS = {
    "Scarcity": {
        "only", "left", "stock", "limited", "hurry", "expires", "expire", "timer",
        "minutes", "seconds", "last", "deal", "offer", "today", "now", "soon"
    },
    "Social Proof": {
        "people", "users", "bought", "viewing", "popular", "rated", "reviews",
        "sold", "joined", "someone", "customers", "trending"
    },
    "Forced Action": {
        "must", "required", "continue", "sign", "signup", "register", "allow",
        "accept", "agree", "enable", "proceed", "complete"
    },
    "Interface Interference": {
        "recommended", "best", "continue", "skip", "no", "yes", "choice",
        "selected", "default", "highlighted"
    },
    "Obstruction": {
        "cancel", "unsubscribe", "contact", "call", "email", "request", "refund",
        "before", "within", "policy"
    },
    "Sneaking": {
        "trial", "renew", "automatically", "monthly", "fee", "shipping", "charges",
        "subscription", "billing", "extra", "included"
    },
}


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "he", "her", "his", "i", "if", "in", "is", "it", "its", "of",
    "on", "or", "our", "she", "that", "the", "their", "them", "this", "to",
    "we", "with", "you", "your"
}


def _forward_func(input_ids, attention_mask):
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    return outputs.logits


lig = LayerIntegratedGradients(_forward_func, model.distilbert.embeddings)


def predict_batch(texts):
    """Predict batch of texts. Returns list of (label, confidence)."""
    if isinstance(texts, str):
        texts = [texts]

    inputs = tokenizer(texts, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)
    pred_ids = torch.argmax(probs, dim=1)

    results = []
    for i, pid in enumerate(pred_ids.tolist()):
        confidence = float(probs[i][pid].item())
        label = model.config.id2label[int(pid)]
        results.append((label, confidence))

    return results


def _get_predicted_class(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)
    pred_id = int(torch.argmax(probs, dim=1).item())
    confidence = float(probs[0][pred_id].item())
    label = model.config.id2label[pred_id]
    return label, confidence, inputs


def _merge_wordpieces(tokens: List[str], scores: List[float]) -> List[Dict[str, Any]]:
    """Merge BERT wordpieces into readable word-level attributions."""
    words = []
    current_word = None
    current_score = 0.0
    current_pieces = 0

    def flush():
        nonlocal current_word, current_score, current_pieces
        if current_word is None:
            return
        clean_word = current_word.strip()
        if clean_word and re.search(r"[A-Za-z0-9]", clean_word):
            words.append({
                "word": clean_word,
                "score": float(current_score),
                "pieces": current_pieces,
            })
        current_word = None
        current_score = 0.0
        current_pieces = 0

    for token, score in zip(tokens, scores):
        if token in [tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token]:
            continue
        if token.startswith("##") and current_word is not None:
            current_word += token[2:]
            current_score += float(score)
            current_pieces += 1
        else:
            flush()
            current_word = token
            current_score = float(score)
            current_pieces = 1

    flush()
    return words


def _importance_level(score: float, max_abs_score: float) -> str:
    if max_abs_score <= 0:
        return "low"
    ratio = abs(score) / max_abs_score
    if ratio >= 0.66:
        return "high"
    if ratio >= 0.33:
        return "medium"
    return "low"


def _build_highlight_words(words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    max_abs = max((abs(w["score"]) for w in words), default=0.0)
    highlighted = []
    for word in words:
        highlighted.append({
            "word": word["word"],
            "score": float(word["score"]),
            "importance": _importance_level(word["score"], max_abs),
        })
    return highlighted


def _label_keyword_matches(label: str, words: List[Dict[str, Any]]) -> List[str]:
    hints = LABEL_KEYWORD_HINTS.get(label, set())
    matches = []
    for word in words:
        normalized = re.sub(r"[^a-z0-9]", "", word["word"].lower())
        if normalized in hints and word["word"] not in matches:
            matches.append(word["word"])
    return matches


def _is_explainable_word(word: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", word.lower())
    if not normalized:
        return False
    if normalized in STOP_WORDS:
        return False
    return len(normalized) > 1 or normalized.isdigit()


def _build_text_explanation(label: str, confidence: float, important_words: List[Dict[str, Any]]) -> str:
    base = LABEL_EXPLANATIONS.get(label, "The model selected this label based on patterns learned during training.")
    words = [w["word"] for w in important_words[:5]]
    if label == "None":
        return f"The model predicted None because it did not find strong evidence of the known dark-pattern classes. {base}"

    if words:
        joined = ", ".join([f'"{w}"' for w in words])
        return f"The model predicted {label} mainly because the words {joined} contributed strongly to the decision. {base}"

    return f"The model predicted {label}. {base}"


def _confidence_explanation(label: str, confidence: float) -> str:
    return (
        f"The confidence score means the model assigned {confidence * 100:.1f}% probability "
        f"to {label} among its known labels. It is a model probability, not a guarantee."
    )


def explain_text(text: str, top_k: int = 5) -> Dict[str, Any]:
    """Return label/confidence plus token attributions using Integrated Gradients."""
    label, confidence, inputs = _get_predicted_class(text)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    baseline_ids = torch.full_like(input_ids, tokenizer.pad_token_id)
    baseline_mask = torch.zeros_like(attention_mask)

    target_idx = int(torch.argmax(model(**inputs).logits, dim=1).item())
    attributions, delta = lig.attribute(
        inputs=input_ids,
        baselines=baseline_ids,
        additional_forward_args=(attention_mask,),
        target=target_idx,
        return_convergence_delta=True,
    )

    token_scores = attributions.sum(dim=-1).squeeze(0)
    tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0))
    scores = token_scores.detach().cpu().tolist()

    token_info = []
    for token, score in zip(tokens, scores):
        if token in [tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token]:
            continue
        token_info.append({"token": token, "score": float(score)})

    top_tokens = sorted(token_info, key=lambda x: abs(x["score"]), reverse=True)[:top_k]
    word_info = _merge_wordpieces(tokens, scores)
    highlighted_words = _build_highlight_words(word_info)
    explainable_words = [w for w in highlighted_words if _is_explainable_word(w["word"])]
    important_words = sorted(explainable_words, key=lambda x: abs(x["score"]), reverse=True)[:top_k]
    keyword_matches = _label_keyword_matches(label, important_words)

    return {
        "text": text,
        "label": label,
        "confidence": confidence,
        "top_tokens": top_tokens,
        "important_words": important_words,
        "highlight_words": highlighted_words,
        "keyword_matches": keyword_matches,
        "label_explanation": LABEL_EXPLANATIONS.get(label, ""),
        "explanation": _build_text_explanation(label, confidence, important_words),
        "confidence_explanation": _confidence_explanation(label, confidence),
        "all_tokens": token_info,
        "all_words": word_info,
        "delta": float(delta.detach().cpu().item()) if hasattr(delta, "detach") else float(delta),
        "target_idx": target_idx,
    }


def split_to_sentences(text):
    # Split on sentence enders (. ? !) while keeping abbreviations naive handling
    tokens = re.split(r'(?<=[\.\?!])\s+', text.strip())
    sentences = [t.strip() for t in tokens if t.strip()]
    return sentences


def predict_lines(text, split_sentences=False, dark_only=True):
    """Split `text` into non-empty lines or sentences and predict each piece.

    If `split_sentences` is True, split on sentence boundaries (., ?, !).

    By default, returns only pieces where a dark pattern is detected. Set
    `dark_only=False` when you need the full audit including "None" labels.

    Returns list of dicts: {"text": piece, "label": label, "confidence": conf, "is_dark": bool}
    """
    if split_sentences:
        pieces = split_to_sentences(text)
    else:
        pieces = [l.strip() for l in text.splitlines() if l.strip()]

    if not pieces:
        return []
    preds = predict_batch(pieces)
    results = []
    for (piece, (lab, conf)) in zip(pieces, preds):
        is_dark = (lab != "None")
        if dark_only and not is_dark:
            continue
        results.append({"text": piece, "label": lab, "confidence": conf, "is_dark": is_dark})
    return results


def explain_lines(text, split_sentences=False, top_k=5, dark_only=True) -> List[Dict[str, Any]]:
    """Return line/sentence-level dark-pattern predictions with XAI explanations.

    By default, only returns explanations for pieces predicted as dark patterns.
    Set `dark_only=False` to include "None" predictions for full auditing.
    """
    if split_sentences:
        pieces = split_to_sentences(text)
    else:
        pieces = [l.strip() for l in text.splitlines() if l.strip()]

    explanations = []
    for piece in pieces:
        explanation = explain_text(piece, top_k=top_k)
        if dark_only and explanation["label"] == "None":
            continue
        explanations.append(explanation)
    return explanations


def _format_important_words(result: Dict[str, Any]) -> str:
    words = result.get("important_words", [])
    if not words:
        return "No strong word-level evidence found"
    return ", ".join([f"{w['word']}({w['score']:.4f}, {w['importance']})" for w in words])


def print_xai_result(result: Dict[str, Any]) -> None:
    print(f"Text: {result['text']}")
    print(f"Prediction: {result['label']}  Confidence: {result['confidence']:.4f}")
    print("Important words:", _format_important_words(result))
    if result.get("keyword_matches"):
        print("Keyword evidence:", ", ".join(result["keyword_matches"]))
    print("Explanation:", result.get("explanation", ""))
    print("Confidence note:", result.get("confidence_explanation", ""))
    print()


# =========================
# 🔍 TEST
# =========================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run line-by-line predictions using the DistilBERT model")
    parser.add_argument("--file", help="Path to a text file with one example per line", default=None)
    parser.add_argument("--text", help="Inline text to analyze (will be split by lines)", default=None)
    parser.add_argument("--sentences", help="Split input into sentences (., ?, !) before predicting", action="store_true")
    parser.add_argument("--xai", help="Show Integrated Gradients token explanations", action="store_true")
    parser.add_argument("--top-k", help="Top tokens to show for XAI", type=int, default=5)
    parser.add_argument("--show-all", help="Show normal/None predictions too", action="store_true")
    args = parser.parse_args()
    dark_only = not args.show_all

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            lines = [l.rstrip("\n") for l in f]
        joined = "\n".join(lines)
        if args.xai:
            results = explain_lines(joined, split_sentences=args.sentences, top_k=args.top_k, dark_only=dark_only)
            if not results:
                print("No dark pattern detected.")
            for r in results:
                print_xai_result(r)
        else:
            results = predict_lines(joined, split_sentences=args.sentences, dark_only=dark_only)
            if not results:
                print("No dark pattern detected.")
            for r in results:
                print(f"Text: {r['text']}")
                print(f"Prediction: {r['label']}  Confidence: {r['confidence']:.4f}\n")
    elif args.text:
        if args.xai:
            results = explain_lines(args.text, split_sentences=args.sentences, top_k=args.top_k, dark_only=dark_only)
            if not results:
                print("No dark pattern detected.")
            for r in results:
                print_xai_result(r)
        else:
            results = predict_lines(args.text, split_sentences=args.sentences, dark_only=dark_only)
            if not results:
                print("No dark pattern detected.")
            for r in results:
                print(f"Text: {r['text']}")
                print(f"Prediction: {r['label']}  Confidence: {r['confidence']:.4f}\n")
    else:
        # fallback sample (single-block split into lines)
        sample = "Congratulations! You’ve been selected as one of the last 3 users eligible for our exclusive premium membership offer.\nThe deal expires in just 05:00 minutes unless you upgrade now.\nDon’t worry — your free trial starts immediately and continues automatically at ₹2,999 per month unless you manually cancel."
        if args.xai:
            results = explain_lines(sample, split_sentences=True, top_k=args.top_k, dark_only=dark_only)
            if not results:
                print("No dark pattern detected.")
            for r in results:
                print_xai_result(r)
        else:
            results = predict_lines(sample, split_sentences=True, dark_only=dark_only)
            if not results:
                print("No dark pattern detected.")
            for r in results:
                print(f"Text: {r['text']}")
                print(f"Prediction: {r['label']}  Confidence: {r['confidence']:.4f}\n")
