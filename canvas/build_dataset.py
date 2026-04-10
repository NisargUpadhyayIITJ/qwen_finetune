#!/usr/bin/env python3
"""Build train/test datasets for the Canvas router model."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import config


GREETING = "Hi I am Sam, your Store voice assistant A.I., ready to help you"
TV_CATEGORY = "television"
SOUNDBAR_CATEGORY = "soundbars"
CANVAS_HISTORY_LENGTH = 5

FAMILY_WEIGHTS = {
    "display_category": 0.08,
    "form_tv_browse": 0.16,
    "product_direct": 0.14,
    "product_price_discount": 0.11,
    "product_reviews": 0.08,
    "product_videos": 0.05,
    "comparison_direct": 0.13,
    "comparison_revisit": 0.07,
    "compare_selection": 0.05,
    "feature_category": 0.08,
    "key_features": 0.05,
}

DISPLAY_TEMPLATES = [
    "Open the list of soundbars.",
    "Show me the soundbar lineup.",
    "Browse all the soundbars.",
    "Take me to the soundbars page.",
    "Pull up the soundbar options.",
    "Let me see the soundbars.",
    "Bring up the soundbar catalog.",
    "Can you show the current soundbar selection?",
]

FORM_TEMPLATES = [
    "I want to check out some {tech_phrase} TVs.",
    "Show me {size_phrase} {tech_phrase} TVs {budget_phrase}.",
    "Help me find a {tech_phrase} TV for {use_phrase} {budget_phrase}.",
    "Recommend {size_phrase} TVs for {use_phrase} {budget_phrase}.",
    "Open TV options for {use_phrase} with {tech_phrase} panels.",
    "I am shopping for a {size_phrase} TV {budget_phrase} mostly for {use_phrase}.",
    "Can you pull up {tech_phrase} TVs for {use_phrase}?",
    "Find me a TV {budget_phrase} with {tech_phrase} display technology.",
]

PRODUCT_DIRECT_TEMPLATES = [
    "Open {product_ref}.",
    "Show me {product_ref}.",
    "Take me to {product_ref}.",
    "Pull up {product_ref}.",
    "I want to see {product_ref}.",
    "Bring up details for {product_ref}.",
    "Open the product page for {product_ref}.",
    "Let me look at {product_ref}.",
]

PRICE_TEMPLATES = [
    "What is the price of this {category_word}?",
    "How much does this {category_word} cost?",
    "Show me the price for this {category_word}.",
    "What is this {category_word} priced at?",
    "Can you tell me the price of this {category_word}?",
    "How much is this {category_word} right now?",
]

DISCOUNT_TEMPLATES = [
    "Are there any discounts on this {category_word}?",
    "Does this {category_word} have any offers?",
    "Show me any deals for this {category_word}.",
    "Is there a promotion on this {category_word}?",
    "Are there savings available on this {category_word}?",
]

REVIEWS_TEMPLATES = [
    "Show me the customer reviews of this {category_word}.",
    "Open reviews for this {category_word}.",
    "What are customers saying about this {category_word}?",
    "Take me to the reviews for this {category_word}.",
    "Let me see user reviews for this {category_word}.",
]

VIDEOS_TEMPLATES = [
    "Show me videos for this {category_word}.",
    "Open product videos for this {category_word}.",
    "Let me watch videos about this {category_word}.",
    "Take me to the videos for this {category_word}.",
    "Show related videos for this {category_word}.",
]

COMPARISON_TEMPLATES = [
    "Compare {product_a} and {product_b}.",
    "Show me the difference between {product_a} and {product_b}.",
    "Put {product_a} next to {product_b}.",
    "I want a side by side comparison of {product_a} and {product_b}.",
    "Which is better, {product_a} or {product_b}?",
    "Can you compare {product_a} with {product_b}?",
]

COMPARISON_REVISIT_TEMPLATES = [
    "Take me back to the comparison between those two {category_word}.",
    "Open the comparison again.",
    "Return to the comparison of the two {category_word} I was viewing.",
    "Show the comparison screen again.",
    "Bring back the side by side view for those {category_word}.",
]

COMPARE_SELECTION_TEMPLATES = [
    "Help me compare these {category_word_plural}.",
    "Which of these {category_word_plural} should I compare?",
    "Open compare mode for this list of {category_word_plural}.",
    "I want to choose {category_word_plural} to compare.",
    "Show me a compare selection screen for these {category_word_plural}.",
]

FEATURE_QUERY_TEMPLATES = {
    "picture": [
        "Tell me about the picture quality on this TV.",
        "Show me the picture features of this TV.",
        "How does the display look on this TV?",
        "Open the picture details for this TV.",
        "What are the visual features on this TV?",
    ],
    "sound": [
        "Tell me about the sound on this product.",
        "Show me the audio features for this product.",
        "How is the sound quality on this product?",
        "Open the sound details for this product.",
        "What sound features does this product have?",
    ],
    "gaming": [
        "Show me the gaming features on this TV.",
        "How is this TV for gaming?",
        "Open the gaming details for this TV.",
        "Tell me about the gaming performance on this TV.",
        "What gaming features does this TV support?",
    ],
    "design": [
        "Tell me about the design of this TV.",
        "Show me the design details for this TV.",
        "What does the design look like on this TV?",
        "Open the design features for this TV.",
        "How is this TV designed?",
    ],
}

KEY_FEATURE_TEMPLATES = [
    "What are the key features of this {category_word}?",
    "What makes this {category_word} different from the others?",
    "Show me the standout features of this {category_word}.",
    "Why is this {category_word} special?",
    "What are the main features of this {category_word}?",
]


def build_canvas_prompt(
    *,
    user_journey: Sequence[Dict[str, Any]],
    recent_conversation: Optional[str],
    rag_output: Dict[str, Any],
    spoken_response: Optional[str],
    canvas_history: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    journey_context = f"USER JOURNEY CACHE (USER'S PROGRESS):\n{json.dumps(list(user_journey), indent=2)}\n"
    recent_context = "CONVERSATION HISTORY (reference only):\n"
    if recent_conversation:
        recent_context += recent_conversation
    else:
        recent_context = "CONVERSATION HISTORY: none\n"

    router_frontend = rag_output.get("router_frontend") or {}
    products_per_query = rag_output.get("products_per_query") or []
    route_payload = rag_output.get("route_payload") or {}

    simplified_recommendations = []
    for product in rag_output.get("recommendations", []):
        if not isinstance(product, dict):
            continue
        raw_features = product.get("features") or []
        simplified_features = []
        for feature in raw_features[:12] if isinstance(raw_features, list) else []:
            if isinstance(feature, dict):
                simplified_features.append(
                    {
                        "feature_id": feature.get("feature_id"),
                        "feature_name": feature.get("feature_name"),
                    }
                )
            elif feature:
                simplified_features.append(str(feature))
        simplified_recommendations.append(
            {
                "sku": product.get("sku"),
                "title": product.get("title"),
                "brand": product.get("brand"),
                "category": product.get("category"),
                "product_type": product.get("product_type"),
                "price": product.get("price"),
                "rating": product.get("rating"),
                "features": simplified_features,
            }
        )

    rag_context = f"RETRIEVED PRODUCT CONTEXT:\n{json.dumps(simplified_recommendations, indent=2)}\n"
    query_group_context = (
        f"PER-QUERY PRODUCT GROUPS:\n{json.dumps(products_per_query, indent=2)}\n"
        if products_per_query
        else "PER-QUERY PRODUCT GROUPS: none\n"
    )
    recent_canvas_history = list(reversed(list(canvas_history or [])))[:CANVAS_HISTORY_LENGTH]
    canvas_history_context = (
        f"RECENT CANVAS HISTORY (last {CANVAS_HISTORY_LENGTH} renders, latest first):\n"
        f"{json.dumps(recent_canvas_history, indent=2)}\n"
        if recent_canvas_history
        else "RECENT CANVAS HISTORY: none\n"
    )
    spoken_context = (
        f"VOICE RESPONSE SUMMARY (already generated):\n{spoken_response.strip()}\n"
        if spoken_response and spoken_response.strip()
        else "VOICE RESPONSE SUMMARY: not generated yet for this turn\n"
    )
    router_frontend_context = (
        f"ROUTER FRONTEND DIRECTIVE:\n{json.dumps(router_frontend, indent=2)}\n"
        if router_frontend
        else "ROUTER FRONTEND DIRECTIVE: none\n"
    )
    route_payload_context = (
        f"ROUTER PAYLOAD:\n{json.dumps(route_payload, indent=2)}\n"
        if route_payload
        else "ROUTER PAYLOAD: none\n"
    )

    return f"""
You are the frontend planning model for SAM. The router has already decided a screen update is needed for this turn.
Choose exactly ONE React component to render, plus the navigation/tool-style payloads that describe the screen change.
Return terse JSON only.

CONTEXT
{journey_context}

{recent_context}

{rag_context}

{query_group_context}

{canvas_history_context}

{router_frontend_context}

{route_payload_context}

{spoken_context}

DECISION FLOW
1) Always include a `navigation` object. It must contain:
   - `type`: one of hero | display | form | compare-selection | product | key-features | product-features | product-faq | product-customer-content | comparison
   - required ids for that route
   - `reason`: short explanation
2) Route semantics:
   - Broad TV browse or recommendation intent -> `form`
   - Category browse -> `display`
   - Specific product / single clear product -> `product`
   - Generic "features", "key features", "top features" -> `key-features`
   - Picture/sound/design/gaming/display category asks -> `product-features` with featureId picture|sound|design|gaming
   - Reviews/videos -> `product-customer-content` with customerTab reviews|videos
   - Compare -> `comparison` when two clear SKUs exist, otherwise `compare-selection`
   - Never use `display-suggested`
3) ID rules:
   - Use exact SKUs and feature IDs from RETRIEVED PRODUCT CONTEXT only.
   - Never invent sku, faqId, or featureId.
   - If the feature is a category ask, use `product-features` with featureId picture|sound|design|gaming. Map "display" to "picture".
4) Form preference rules:
   - Include `form_preferences` only when the user explicitly stated budget, primary use, screen size, or display technology.
   - Save only fields explicitly stated by the user.
   - If the form is opening in the same turn, set `deferred` to true.
5) Experience rules:
   - Include `experience` only when the request clearly matches one of the known experience ids.
6) Component mapping:
   - form | hero | display | compare-selection -> `Display`
   - product | product-faq | product-customer-content -> `Product`
   - key-features | product-features -> `Feature`
   - comparison -> `Comparison`
7) Output JSON ONLY (no prose, no markdown):
   {{
     "component":"Display"|"Product"|"Comparison"|"Feature",
     "props":{{...}},
     "navigation":{{...}},
     "form_preferences":{{"reason":"...","deferred":true|false}},
     "experience":{{"experience_id":"..."}} ,
     "reason":"..."
   }}
   - `props.products` should carry sku objects when product cards are relevant.
   - Copy useful route data into props when appropriate: routeType, selectedFeatureId, customerTab, formPreferences.
     """


@dataclass(frozen=True)
class ProductRecord:
    sku: str
    title: str
    brand: str
    category: str
    price: Optional[float]
    rating: Optional[float]
    description: str
    features: Tuple[Dict[str, Any], ...]
    offers: Tuple[Dict[str, Any], ...]
    reviews: Tuple[Dict[str, Any], ...]
    videos: Tuple[Dict[str, Any], ...]
    size_inches: Optional[int]
    search_text: str

    @property
    def category_word(self) -> str:
        return "TV" if self.is_tv else "soundbar"

    @property
    def category_word_plural(self) -> str:
        return "TVs" if self.is_tv else "soundbars"

    @property
    def is_tv(self) -> bool:
        return "tv" in self.category.lower()

    @property
    def is_soundbar(self) -> bool:
        return "soundbar" in self.category.lower()


def _normalize_feature_list(raw_features: Any) -> Tuple[Dict[str, Any], ...]:
    normalized: List[Dict[str, Any]] = []
    if not isinstance(raw_features, list):
        return tuple(normalized)
    for feature in raw_features:
        if isinstance(feature, dict):
            normalized.append(
                {
                    "feature_id": str(feature.get("feature_id") or "").strip(),
                    "feature_name": str(feature.get("feature_name") or "").strip(),
                    "feature_description": str(feature.get("feature_description") or "").strip(),
                }
            )
        elif feature:
            text = str(feature).strip()
            normalized.append(
                {
                    "feature_id": "",
                    "feature_name": text,
                    "feature_description": text,
                }
            )
    return tuple(normalized)


def _extract_size_inches(title: str) -> Optional[int]:
    match = re.search(r"(\d{2,3})\s*(?:\"|inch|inches|class)", title, re.IGNORECASE)
    return int(match.group(1)) if match else None


def _to_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except Exception:
        return None


def load_catalog(path: Path) -> List[ProductRecord]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    products = raw.get("products") if isinstance(raw, dict) else raw
    if not isinstance(products, list):
        raise ValueError(f"Unsupported product catalog format at {path}")

    records: List[ProductRecord] = []
    for item in products:
        if not isinstance(item, dict):
            continue
        sku = str(item.get("sku") or "").strip()
        title = str(item.get("title") or item.get("name") or sku).strip()
        if not sku or not title:
            continue
        description = str(item.get("description") or "").strip()
        feature_list = _normalize_feature_list(item.get("features"))
        search_text = " ".join(
            [
                title,
                description,
                str(item.get("category") or ""),
                " ".join(feature.get("feature_name") for feature in feature_list if feature.get("feature_name")),
            ]
        ).lower()
        records.append(
            ProductRecord(
                sku=sku,
                title=title,
                brand=str(item.get("brand") or "Sony").strip() or "Sony",
                category=str(item.get("category") or "").strip() or "general",
                price=_to_float(item.get("price")),
                rating=_to_float(item.get("rating")),
                description=description,
                features=feature_list,
                offers=tuple(x for x in item.get("offers") or [] if isinstance(x, dict)),
                reviews=tuple(x for x in item.get("reviews") or [] if isinstance(x, dict)),
                videos=tuple(x for x in item.get("overall_videos") or [] if isinstance(x, dict)),
                size_inches=_extract_size_inches(title),
                search_text=search_text,
            )
        )
    return records


def load_seed_examples(path: Path, catalog_by_sku: Dict[str, ProductRecord]) -> List[Dict[str, Any]]:
    if not path.exists():
        return []

    examples: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        messages = row.get("messages") or []
        if len(messages) < 3:
            continue
        try:
            raw_output = json.loads(messages[-1]["content"])
        except Exception:
            continue
        canonical = canonicalize_output(raw_output, catalog_by_sku)
        metadata = {
            "family": "seed",
            "source": "logs_jsonl",
            "component": canonical["component"],
            "navigation_type": canonical["navigation"]["type"],
        }
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": messages[0]["content"]},
                    {"role": "user", "content": messages[1]["content"]},
                    {"role": "assistant", "content": dumps_json(canonical)},
                ],
                "metadata": metadata,
            }
        )
    return examples


def _feature_names(product: ProductRecord, limit: int = 5) -> List[str]:
    names = [feature.get("feature_name") for feature in product.features if feature.get("feature_name")]
    return names[:limit]


def _card(product: ProductRecord, *, feature_limit: int = 5) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "sku": product.sku,
        "title": product.title,
    }
    if product.price is not None:
        payload["price"] = product.price
    if product.rating is not None:
        payload["rating"] = product.rating
    feature_names = _feature_names(product, limit=feature_limit)
    if feature_names:
        payload["features"] = feature_names
    return payload


def _prompt_product(product: ProductRecord) -> Dict[str, Any]:
    return {
        "sku": product.sku,
        "title": product.title,
        "brand": product.brand,
        "category": product.category,
        "product_type": None,
        "price": product.price,
        "rating": product.rating,
        "features": list(product.features[:8]),
    }


def _query_group(query: str, products: Sequence[ProductRecord]) -> Dict[str, Any]:
    return {
        "query": query,
        "products": [
            {
                "sku": product.sku,
                "title": product.title,
                "price": product.price,
                "rating": product.rating,
                "features": _feature_names(product, limit=3),
                "context_origin": "search",
            }
            for product in products
        ],
    }


def _display_tech(product: ProductRecord) -> Optional[str]:
    text = product.search_text
    if "mini led" in text or "mini-led" in text:
        return "mini-led"
    if "oled" in text:
        return "oled"
    if "qled" in text:
        return "qled"
    if " led " in f" {text} ":
        return "led"
    return None


def _matches_budget(product: ProductRecord, budget_range: str) -> bool:
    if product.price is None:
        return True
    if budget_range == "under-1000":
        return product.price < 1000
    if budget_range == "1000-1999":
        return 1000 <= product.price < 2000
    if budget_range == "2000-plus":
        return product.price >= 2000
    return True


def _matches_screen_size(product: ProductRecord, screen_size: str) -> bool:
    if product.size_inches is None:
        return True
    if screen_size == "40-55":
        return product.size_inches <= 55
    if screen_size == "56-75":
        return 56 <= product.size_inches <= 75
    if screen_size == "76-plus":
        return product.size_inches >= 76
    return True


def _matches_primary_use(product: ProductRecord, primary_use: str) -> bool:
    text = product.search_text
    if primary_use == "gaming":
        return any(term in text for term in ("gaming", "ps5", "vrr", "allm", "120hz", "120 hz"))
    if primary_use == "movies-tv":
        return any(term in text for term in ("cinema", "movie", "movies", "dolby", "acoustic", "contrast"))
    if primary_use == "general-use":
        return True
    return True


def _tech_phrase(display_technology: Optional[str]) -> str:
    mapping = {
        "mini-led": "Mini LED",
        "oled": "OLED",
        "qled": "QLED",
        "led": "LED",
        None: "Sony",
    }
    return mapping.get(display_technology, "Sony")


def _budget_phrase(budget_range: Optional[str]) -> str:
    mapping = {
        "under-1000": "under $1000",
        "1000-1999": "under $2000",
        "2000-plus": "over $2000",
        None: "",
    }
    return mapping.get(budget_range, "")


def _size_phrase(screen_size: Optional[str]) -> str:
    mapping = {
        "40-55": "40 to 55 inch",
        "56-75": "56 to 75 inch",
        "76-plus": "76 inch and larger",
        None: "",
    }
    return mapping.get(screen_size, "")


def _use_phrase(primary_use: Optional[str]) -> str:
    mapping = {
        "gaming": "gaming",
        "movies-tv": "movies",
        "general-use": "everyday viewing",
        None: "general use",
    }
    return mapping.get(primary_use, "general use")


def _product_ref(product: ProductRecord, rng: random.Random) -> str:
    patterns = [
        r"\b(?:HT-[A-Z0-9]+|SA-[A-Z0-9]+)\b",
        r"\bBRAVIA\s+\d+(?:\s+II)?\b",
        r"\bXR\d+[A-Z]?\b",
        r"\bX\d{2,3}[A-Z]?\b",
        r"\bZ\d{1,2}[A-Z]?\b",
        r"\bA\d{1,2}[A-Z]?\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, product.title, re.IGNORECASE)
        if match:
            return match.group(0)
    if rng.random() < 0.5:
        return product.title
    return product.title.split("(")[0].strip()


def _recent_conversation(turns: Sequence[Tuple[str, str]], *, start: datetime) -> str:
    lines = ["RECENT_TURNS (latest first, user/assistant pairs with timestamps):"]
    timestamp = start
    rendered: List[str] = []
    for role, text in turns:
        rendered.append(f"[{timestamp.strftime('%Y-%m-%d %H:%M:%S')}] {role}: {text}")
        timestamp -= timedelta(seconds=12)
    for idx, line in enumerate(reversed(rendered), start=1):
        lines.append(f"{idx}. {line}")
    return "\n".join(lines)


def _journey(turns: Sequence[Tuple[str, str]], *, base_ts: float, category: str) -> List[Dict[str, Any]]:
    payload: List[Dict[str, Any]] = []
    current_ts = base_ts
    for idx, (role, text) in enumerate(turns, start=1):
        payload.append(
            {
                "turn": idx,
                "role": role,
                "text": text,
                "category": category,
                "timestamp": current_ts,
            }
        )
        current_ts += 9.0
    return payload


def _assistant_output(
    *,
    component: str,
    props: Dict[str, Any],
    navigation: Dict[str, Any],
    reason: str,
    form_preferences: Optional[Dict[str, Any]] = None,
    experience: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "component": component,
        "props": props,
        "navigation": navigation,
        "form_preferences": form_preferences,
        "experience": experience,
        "reason": reason,
    }


def _discount_info(product: ProductRecord) -> Optional[Dict[str, Any]]:
    discount_percent: Optional[float] = None
    match = re.search(r"(\d{1,2})%\s*off", product.search_text)
    if match:
        discount_percent = float(match.group(1))

    offer = product.offers[0] if product.offers else None
    if discount_percent is None and not offer:
        return None

    payload: Dict[str, Any] = {}
    if discount_percent is not None:
        payload["discountPercent"] = discount_percent
    if offer:
        label = str(offer.get("label") or "").strip()
        value = str(offer.get("value") or "").strip()
        if label:
            payload["offerLabel"] = label
        if value:
            payload["offerValue"] = value
    return payload or None


def canonicalize_output(raw_output: Dict[str, Any], catalog_by_sku: Dict[str, ProductRecord]) -> Dict[str, Any]:
    component = str(raw_output.get("component") or "").strip() or "Display"
    raw_props = raw_output.get("props") if isinstance(raw_output.get("props"), dict) else {}
    raw_navigation = raw_output.get("navigation") if isinstance(raw_output.get("navigation"), dict) else {}

    nav_type = str(
        raw_navigation.get("type")
        or raw_navigation.get("resolvedType")
        or raw_navigation.get("requestedType")
        or raw_props.get("routeType")
        or ""
    ).strip()
    nav_type = {
        "product-feature": "key-features",
        "product-feature-detail": "product-features",
    }.get(nav_type, nav_type)

    def normalize_card(item: Any) -> Dict[str, Any]:
        if isinstance(item, dict):
            sku = str(item.get("sku") or item.get("id") or "").strip()
        else:
            sku = str(item or "").strip()
        product = catalog_by_sku.get(sku)
        if product:
            return _card(product)
        card = {"sku": sku}
        if isinstance(item, dict):
            for key in ("title", "price", "rating", "features"):
                if item.get(key) is not None:
                    card[key] = item.get(key)
        return card

    props: Dict[str, Any] = {}
    navigation: Dict[str, Any] = {"type": nav_type or "display"}
    if raw_navigation.get("reason"):
        navigation["reason"] = raw_navigation["reason"]

    if component == "Display":
        props["routeType"] = raw_props.get("routeType") or ("browse" if navigation["type"] == "form" else navigation["type"])
        if navigation["type"] == "form":
            props.setdefault("selectedFeatureId", None)
            props.setdefault("customerTab", None)
        products = raw_props.get("products") if isinstance(raw_props.get("products"), list) else []
        props["products"] = [normalize_card(item) for item in products]
    elif component == "Comparison":
        products = raw_props.get("products") if isinstance(raw_props.get("products"), list) else []
        props["routeType"] = "comparison"
        props["products"] = [normalize_card(item) for item in products]
        sku_a = str(raw_navigation.get("sku") or raw_navigation.get("skuA") or raw_props.get("sku") or "").strip()
        sku_b = str(raw_navigation.get("sku2") or raw_navigation.get("skuB") or raw_props.get("sku2") or "").strip()
        if sku_a:
            navigation["sku"] = sku_a
        if sku_b:
            navigation["sku2"] = sku_b
    elif component == "Feature":
        sku = str(raw_props.get("sku") or raw_navigation.get("sku") or raw_navigation.get("id") or "").strip()
        props["sku"] = sku
        props["routeType"] = "key-features" if navigation["type"] == "key-features" else "product-features"
        selected_feature_id = str(
            raw_props.get("selectedFeatureId") or raw_props.get("featureId") or raw_navigation.get("featureId") or ""
        ).strip()
        props["selectedFeatureId"] = selected_feature_id
        if navigation["type"] == "product-features" and sku:
            navigation["sku"] = sku
            if selected_feature_id:
                navigation["featureId"] = selected_feature_id
    else:
        sku = str(
            raw_props.get("sku")
            or raw_navigation.get("sku")
            or raw_navigation.get("id")
            or (raw_props.get("product") or {}).get("sku")
            or ""
        ).strip()
        props["sku"] = sku
        props["routeType"] = "product-customer-content" if navigation["type"] == "product-customer-content" else "product"
        price = raw_props.get("price")
        if price is None and isinstance(raw_props.get("product"), dict):
            price = raw_props["product"].get("price")
        if price is not None:
            props["price"] = price
        customer_tab = str(raw_props.get("customerTab") or raw_navigation.get("customerTab") or "").strip()
        if customer_tab:
            props["customerTab"] = customer_tab
            navigation["customerTab"] = customer_tab
        if sku:
            navigation["sku"] = sku
        if isinstance(raw_props.get("discountInfo"), dict):
            props["discountInfo"] = raw_props["discountInfo"]

    form_preferences = raw_output.get("form_preferences")
    form_preferences = form_preferences if isinstance(form_preferences, dict) else None
    experience = raw_output.get("experience")
    experience = experience if isinstance(experience, dict) else None

    return _assistant_output(
        component=component,
        props=props,
        navigation=navigation,
        form_preferences=form_preferences,
        experience=experience,
        reason=str(raw_output.get("reason") or "").strip(),
    )


def dumps_json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _build_messages(
    *,
    query: str,
    family: str,
    recommendations: Sequence[ProductRecord],
    products_per_query: Sequence[Dict[str, Any]],
    user_journey: Sequence[Tuple[str, str]],
    recent_turns: Sequence[Tuple[str, str]],
    route_payload: Dict[str, Any],
    assistant_output: Dict[str, Any],
    canvas_history: Optional[Sequence[Dict[str, Any]]] = None,
    source: str = "synthetic",
) -> Dict[str, Any]:
    base_ts = 1775817000 + len(query) * 3
    journey = _journey(user_journey, base_ts=base_ts, category="general")
    recent_conversation = _recent_conversation(
        recent_turns,
        start=datetime(2026, 4, 10, 10, 30, 0),
    )

    rag_output = {
        "recommendations": [_prompt_product(product) for product in recommendations],
        "products_per_query": list(products_per_query),
        "router_frontend": {
            "screen_change": True,
            "frontend_hint": None,
            "feature_category": None,
            "customer_tab": None,
            "reason": route_payload.get("reason"),
        },
        "route_payload": route_payload,
    }

    system_prompt = build_canvas_prompt(
        user_journey=journey,
        recent_conversation=recent_conversation,
        rag_output=rag_output,
        spoken_response=None,
        canvas_history=list(canvas_history or []),
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"User query: '{query}'.\nReturn ONLY the JSON per OUTPUT FORMAT.",
        },
        {"role": "assistant", "content": dumps_json(assistant_output)},
    ]
    return {
        "messages": messages,
        "metadata": {
            "family": family,
            "source": source,
            "component": assistant_output["component"],
            "navigation_type": assistant_output["navigation"]["type"],
        },
    }


class DatasetBuilder:
    def __init__(self, products: Sequence[ProductRecord], *, split: str, seed: int):
        self.products = list(products)
        self.products_by_sku = {product.sku: product for product in self.products}
        self.split = split
        self.rng = random.Random(seed)
        self.tvs = [product for product in self.products if product.is_tv]
        self.soundbars = [product for product in self.products if product.is_soundbar]

    def choose(self, items: Sequence[Any]) -> Any:
        return items[self.rng.randrange(len(items))]

    def sample(self, items: Sequence[Any], k: int) -> List[Any]:
        if len(items) <= k:
            return list(items)
        return self.rng.sample(list(items), k)

    def split_templates(self, templates: Sequence[str]) -> Sequence[str]:
        cut = max(1, int(len(templates) * 0.75))
        return templates[:cut] if self.split == "train" else templates[cut:]

    def build_display_category(self) -> Dict[str, Any]:
        products = self.sample(self.soundbars, self.rng.randint(4, 6))
        query = self.choose(self.split_templates(DISPLAY_TEMPLATES))
        assistant_output = _assistant_output(
            component="Display",
            props={"routeType": "display", "products": [_card(product, feature_limit=3) for product in products]},
            navigation={"type": "display", "reason": "Show the soundbar category listing."},
            form_preferences=None,
            experience=None,
            reason="User asked to browse soundbars.",
        )
        return _build_messages(
            query=query,
            family="display_category",
            recommendations=products,
            products_per_query=[_query_group("soundbars", products)],
            user_journey=[("assistant", GREETING), ("user", query)],
            recent_turns=[("assistant", GREETING)],
            route_payload={
                "decision": "call_tool",
                "tool": "product_knowledge_base_retriever",
                "parameters": {"query": "soundbars"},
                "history_skus": [],
                "screen_change": True,
                "reason": "Category browse for soundbars.",
            },
            assistant_output=assistant_output,
        )

    def build_form_tv_browse(self) -> Dict[str, Any]:
        preferences: Dict[str, str] = {}
        if self.rng.random() < 0.9:
            preferences["displayTechnology"] = self.choose(["mini-led", "oled", "qled", "led"])
        if self.rng.random() < 0.75:
            preferences["budgetRange"] = self.choose(["under-1000", "1000-1999", "2000-plus"])
        if self.rng.random() < 0.7:
            preferences["screenSize"] = self.choose(["40-55", "56-75", "76-plus"])
        if self.rng.random() < 0.7:
            preferences["primaryUse"] = self.choose(["gaming", "movies-tv", "general-use"])
        if not preferences:
            preferences["displayTechnology"] = "oled"

        pool = list(self.tvs)
        if "displayTechnology" in preferences:
            filtered = [product for product in pool if _display_tech(product) == preferences["displayTechnology"]]
            if filtered:
                pool = filtered
        for key, matcher in (
            ("budgetRange", _matches_budget),
            ("screenSize", _matches_screen_size),
            ("primaryUse", _matches_primary_use),
        ):
            if key in preferences:
                filtered = [product for product in pool if matcher(product, preferences[key])]
                if filtered:
                    pool = filtered
        if len(pool) < 4:
            pool = [product for product in self.tvs if _display_tech(product) == preferences.get("displayTechnology")] or self.tvs
        products = self.sample(pool, min(len(pool), self.rng.randint(4, 6)))

        query_template = self.choose(self.split_templates(FORM_TEMPLATES))
        query = query_template.format(
            tech_phrase=_tech_phrase(preferences.get("displayTechnology")),
            budget_phrase=_budget_phrase(preferences.get("budgetRange")),
            size_phrase=_size_phrase(preferences.get("screenSize")),
            use_phrase=_use_phrase(preferences.get("primaryUse")),
        )
        query = re.sub(r"\s+", " ", query).replace(" .", ".").strip()

        form_preferences = {
            "tool": "save_tv_form_preferences",
            "saved": {
                key: preferences[key]
                for key in ("budgetRange", "primaryUse", "screenSize", "displayTechnology")
                if key in preferences
            },
            "deferred": True,
            "reason": "Recommendation requests should persist TV preferences before showing results.",
        }
        assistant_output = _assistant_output(
            component="Display",
            props={
                "products": [_card(product) for product in products],
                "routeType": "browse",
                "selectedFeatureId": None,
                "customerTab": None,
            },
            navigation={"type": "form", "reason": "Broad television browse should open the preference form."},
            form_preferences=form_preferences,
            experience=None,
            reason="User is browsing TVs with explicit shopping preferences.",
        )
        return _build_messages(
            query=query,
            family="form_tv_browse",
            recommendations=products,
            products_per_query=[_query_group("tv browse", products)],
            user_journey=[("assistant", GREETING), ("user", query)],
            recent_turns=[("assistant", GREETING)],
            route_payload={
                "decision": "call_tool",
                "tool": "product_knowledge_base_retriever",
                "parameters": {"query": "tv recommendations"},
                "history_skus": [],
                "screen_change": True,
                "reason": "Broad TV browse should open the preference form.",
            },
            assistant_output=assistant_output,
        )

    def _single_product_context(self, product: ProductRecord) -> Tuple[List[ProductRecord], Sequence[Tuple[str, str]], Sequence[Tuple[str, str]]]:
        distractors = [candidate for candidate in (self.tvs if product.is_tv else self.soundbars) if candidate.sku != product.sku]
        recommendations = [product] + self.sample(distractors, min(2, len(distractors)))
        previous_query = f"Show me {_product_ref(product, self.rng)}."
        assistant_text = f"Here is {product.title}."
        user_journey = [("assistant", GREETING), ("user", previous_query), ("assistant", assistant_text)]
        recent_turns = [("assistant", assistant_text), ("user", previous_query), ("assistant", GREETING)]
        return recommendations, user_journey, recent_turns

    def build_product_direct(self) -> Dict[str, Any]:
        product = self.choose(self.products)
        recommendations, user_journey, recent_turns = self._single_product_context(product)
        query = self.choose(self.split_templates(PRODUCT_DIRECT_TEMPLATES)).format(
            product_ref=_product_ref(product, self.rng)
        )
        assistant_output = _assistant_output(
            component="Product",
            props={"sku": product.sku, "routeType": "product"},
            navigation={"type": "product", "sku": product.sku, "reason": "Show the selected product."},
            form_preferences=None,
            experience=None,
            reason="User requested one specific product.",
        )
        return _build_messages(
            query=query,
            family="product_direct",
            recommendations=recommendations,
            products_per_query=[_query_group(product.title, recommendations)],
            user_journey=user_journey + [("user", query)],
            recent_turns=recent_turns,
            route_payload={
                "decision": "call_tool",
                "tool": "product_knowledge_base_retriever",
                "parameters": {"query": product.title},
                "history_skus": [],
                "screen_change": True,
                "reason": "Specific product request.",
            },
            assistant_output=assistant_output,
        )

    def build_product_price_discount(self) -> Dict[str, Any]:
        product = self.choose(self.products)
        recommendations, user_journey, recent_turns = self._single_product_context(product)
        is_discount = self.rng.random() < 0.35
        templates = DISCOUNT_TEMPLATES if is_discount else PRICE_TEMPLATES
        query = self.choose(self.split_templates(templates)).format(category_word=product.category_word)

        props: Dict[str, Any] = {"sku": product.sku, "routeType": "product"}
        if product.price is not None:
            props["price"] = product.price
        if is_discount:
            discount_info = _discount_info(product)
            if discount_info:
                props["discountInfo"] = discount_info

        assistant_output = _assistant_output(
            component="Product",
            props=props,
            navigation={
                "type": "product",
                "sku": product.sku,
                "reason": "Keep the shopper on the current product detail view.",
            },
            form_preferences=None,
            experience=None,
            reason="User asked for price or discount information about the current product.",
        )
        return _build_messages(
            query=query,
            family="product_price_discount",
            recommendations=recommendations,
            products_per_query=[_query_group(product.title, recommendations)],
            user_journey=user_journey + [("user", query)],
            recent_turns=recent_turns,
            route_payload={
                "decision": "use_history",
                "tool": None,
                "parameters": {},
                "history_skus": [product.sku],
                "screen_change": True,
                "reason": "Price and discount follow-ups stay on the current product page.",
            },
            assistant_output=assistant_output,
        )

    def build_product_reviews(self) -> Dict[str, Any]:
        pool = [product for product in self.products if product.reviews]
        product = self.choose(pool or self.products)
        recommendations, user_journey, recent_turns = self._single_product_context(product)
        query = self.choose(self.split_templates(REVIEWS_TEMPLATES)).format(category_word=product.category_word)
        assistant_output = _assistant_output(
            component="Product",
            props={"sku": product.sku, "routeType": "product-customer-content", "customerTab": "reviews"},
            navigation={
                "type": "product-customer-content",
                "sku": product.sku,
                "customerTab": "reviews",
                "reason": "Open customer reviews for the current product.",
            },
            form_preferences=None,
            experience=None,
            reason="User asked to inspect customer reviews.",
        )
        return _build_messages(
            query=query,
            family="product_reviews",
            recommendations=recommendations,
            products_per_query=[_query_group(product.title, recommendations)],
            user_journey=user_journey + [("user", query)],
            recent_turns=recent_turns,
            route_payload={
                "decision": "use_history",
                "tool": None,
                "parameters": {},
                "history_skus": [product.sku],
                "screen_change": True,
                "reason": "Reviews request for current product.",
            },
            assistant_output=assistant_output,
        )

    def build_product_videos(self) -> Dict[str, Any]:
        pool = [product for product in self.products if product.videos]
        product = self.choose(pool or self.products)
        recommendations, user_journey, recent_turns = self._single_product_context(product)
        query = self.choose(self.split_templates(VIDEOS_TEMPLATES)).format(category_word=product.category_word)
        assistant_output = _assistant_output(
            component="Product",
            props={"sku": product.sku, "routeType": "product-customer-content", "customerTab": "videos"},
            navigation={
                "type": "product-customer-content",
                "sku": product.sku,
                "customerTab": "videos",
                "reason": "Open product videos for the current product.",
            },
            form_preferences=None,
            experience=None,
            reason="User asked to watch product videos.",
        )
        return _build_messages(
            query=query,
            family="product_videos",
            recommendations=recommendations,
            products_per_query=[_query_group(product.title, recommendations)],
            user_journey=user_journey + [("user", query)],
            recent_turns=recent_turns,
            route_payload={
                "decision": "use_history",
                "tool": None,
                "parameters": {},
                "history_skus": [product.sku],
                "screen_change": True,
                "reason": "Video request for current product.",
            },
            assistant_output=assistant_output,
        )

    def _comparison_pair(self) -> Tuple[ProductRecord, ProductRecord]:
        category_pool = self.tvs if self.rng.random() < 0.65 else self.soundbars
        product_a, product_b = self.sample(category_pool, 2)
        return product_a, product_b

    def build_comparison_direct(self) -> Dict[str, Any]:
        product_a, product_b = self._comparison_pair()
        products = [product_a, product_b]
        query = self.choose(self.split_templates(COMPARISON_TEMPLATES)).format(
            product_a=_product_ref(product_a, self.rng),
            product_b=_product_ref(product_b, self.rng),
        )
        assistant_output = _assistant_output(
            component="Comparison",
            props={"routeType": "comparison", "products": [_card(product_a), _card(product_b)]},
            navigation={
                "type": "comparison",
                "sku": product_a.sku,
                "sku2": product_b.sku,
                "reason": "User explicitly requested a comparison.",
            },
            form_preferences=None,
            experience=None,
            reason="User requested a side by side comparison.",
        )
        return _build_messages(
            query=query,
            family="comparison_direct",
            recommendations=products,
            products_per_query=[_query_group("comparison", products)],
            user_journey=[("assistant", GREETING), ("user", query)],
            recent_turns=[("assistant", GREETING)],
            route_payload={
                "decision": "history_and_tool",
                "tool": "product_knowledge_base_retriever",
                "parameters": {"query": [product_a.title, product_b.title]},
                "history_skus": [],
                "screen_change": True,
                "reason": "Direct comparison request.",
            },
            assistant_output=assistant_output,
        )

    def build_comparison_revisit(self) -> Dict[str, Any]:
        product_a, product_b = self._comparison_pair()
        previous_output = _assistant_output(
            component="Comparison",
            props={"routeType": "comparison", "products": [_card(product_a), _card(product_b)]},
            navigation={
                "type": "comparison",
                "sku": product_a.sku,
                "sku2": product_b.sku,
                "reason": "Previous comparison already open.",
            },
            form_preferences=None,
            experience=None,
            reason="Previous comparison view.",
        )
        query = self.choose(self.split_templates(COMPARISON_REVISIT_TEMPLATES)).format(
            category_word=product_a.category_word_plural.lower()
        )
        assistant_output = _assistant_output(
            component="Comparison",
            props={"routeType": "comparison", "products": [_card(product_a), _card(product_b)]},
            navigation={
                "type": "comparison",
                "sku": product_a.sku,
                "sku2": product_b.sku,
                "reason": "Return to the existing comparison view.",
            },
            form_preferences=None,
            experience=None,
            reason="User wants to revisit the existing comparison.",
        )
        previous_query = self.choose(self.split_templates(COMPARISON_TEMPLATES)).format(
            product_a=_product_ref(product_a, self.rng),
            product_b=_product_ref(product_b, self.rng),
        )
        return _build_messages(
            query=query,
            family="comparison_revisit",
            recommendations=[product_a, product_b],
            products_per_query=[_query_group("comparison revisit", [product_a, product_b])],
            user_journey=[
                ("assistant", GREETING),
                ("user", previous_query),
                ("assistant", "I am showing the comparison now."),
                ("user", query),
            ],
            recent_turns=[
                ("assistant", "I am showing the comparison now."),
                ("user", previous_query),
                ("assistant", GREETING),
            ],
            route_payload={
                "decision": "use_history",
                "tool": None,
                "parameters": {},
                "history_skus": [product_a.sku, product_b.sku],
                "screen_change": True,
                "reason": "User wants the previous comparison screen again.",
            },
            assistant_output=assistant_output,
            canvas_history=[previous_output],
        )

    def build_compare_selection(self) -> Dict[str, Any]:
        category_pool = self.soundbars if self.rng.random() < 0.55 else self.tvs
        products = self.sample(category_pool, self.rng.randint(4, 6))
        first = products[0]
        query = self.choose(self.split_templates(COMPARE_SELECTION_TEMPLATES)).format(
            category_word_plural=first.category_word_plural.lower()
        )
        assistant_output = _assistant_output(
            component="Display",
            props={"routeType": "compare-selection", "products": [_card(product) for product in products]},
            navigation={"type": "compare-selection", "reason": "Let the shopper pick items to compare."},
            form_preferences=None,
            experience=None,
            reason="User wants a compare-selection screen instead of an immediate pair.",
        )
        return _build_messages(
            query=query,
            family="compare_selection",
            recommendations=products,
            products_per_query=[_query_group("compare candidates", products)],
            user_journey=[
                ("assistant", GREETING),
                ("user", f"Show me {first.category_word_plural.lower()}."),
                ("assistant", f"I am showing {first.category_word_plural.lower()} now."),
                ("user", query),
            ],
            recent_turns=[
                ("assistant", f"I am showing {first.category_word_plural.lower()} now."),
                ("user", f"Show me {first.category_word_plural.lower()}."),
                ("assistant", GREETING),
            ],
            route_payload={
                "decision": "use_history",
                "tool": None,
                "parameters": {},
                "history_skus": [product.sku for product in products[:2]],
                "screen_change": True,
                "reason": "Comparison requested without a specific pair.",
            },
            assistant_output=assistant_output,
        )

    def build_feature_category(self) -> Dict[str, Any]:
        product = self.choose(self.products)
        recommendations, user_journey, recent_turns = self._single_product_context(product)
        available_features = ["sound"]
        if product.is_tv:
            available_features = ["picture", "gaming", "design", "sound"]
        feature_id = self.choose(available_features)
        query = self.choose(self.split_templates(FEATURE_QUERY_TEMPLATES[feature_id]))
        assistant_output = _assistant_output(
            component="Feature",
            props={"sku": product.sku, "routeType": "product-features", "selectedFeatureId": feature_id},
            navigation={
                "type": "product-features",
                "sku": product.sku,
                "featureId": feature_id,
                "reason": f"Open the {feature_id} feature view for the current product.",
            },
            form_preferences=None,
            experience=None,
            reason="User asked about a specific feature category.",
        )
        return _build_messages(
            query=query,
            family="feature_category",
            recommendations=recommendations,
            products_per_query=[_query_group(product.title, recommendations)],
            user_journey=user_journey + [("user", query)],
            recent_turns=recent_turns,
            route_payload={
                "decision": "use_history",
                "tool": None,
                "parameters": {},
                "history_skus": [product.sku],
                "screen_change": True,
                "reason": "Feature follow-up for the current product.",
            },
            assistant_output=assistant_output,
        )

    def build_key_features(self) -> Dict[str, Any]:
        product = self.choose(self.products)
        recommendations, user_journey, recent_turns = self._single_product_context(product)
        query = self.choose(self.split_templates(KEY_FEATURE_TEMPLATES)).format(category_word=product.category_word)
        assistant_output = _assistant_output(
            component="Feature",
            props={"sku": product.sku, "routeType": "key-features", "selectedFeatureId": ""},
            navigation={
                "type": "key-features",
                "sku": product.sku,
                "reason": "Highlight the standout features of the current product.",
            },
            form_preferences=None,
            experience=None,
            reason="User asked for high-level key features.",
        )
        return _build_messages(
            query=query,
            family="key_features",
            recommendations=recommendations,
            products_per_query=[_query_group(product.title, recommendations)],
            user_journey=user_journey + [("user", query)],
            recent_turns=recent_turns,
            route_payload={
                "decision": "use_history",
                "tool": None,
                "parameters": {},
                "history_skus": [product.sku],
                "screen_change": True,
                "reason": "Generic feature summary request.",
            },
            assistant_output=assistant_output,
        )

    def build_sample(self, family: str) -> Dict[str, Any]:
        return {
            "display_category": self.build_display_category,
            "form_tv_browse": self.build_form_tv_browse,
            "product_direct": self.build_product_direct,
            "product_price_discount": self.build_product_price_discount,
            "product_reviews": self.build_product_reviews,
            "product_videos": self.build_product_videos,
            "comparison_direct": self.build_comparison_direct,
            "comparison_revisit": self.build_comparison_revisit,
            "compare_selection": self.build_compare_selection,
            "feature_category": self.build_feature_category,
            "key_features": self.build_key_features,
        }[family]()


def _signature(sample: Dict[str, Any]) -> str:
    raw = json.dumps(sample["messages"], ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _family_targets(total: int) -> Dict[str, int]:
    targets = {family: int(total * weight) for family, weight in FAMILY_WEIGHTS.items()}
    assigned = sum(targets.values())
    families = list(FAMILY_WEIGHTS.keys())
    idx = 0
    while assigned < total:
        family = families[idx % len(families)]
        targets[family] += 1
        assigned += 1
        idx += 1
    return targets


def _generate_split(
    *,
    builder: DatasetBuilder,
    total: int,
    existing_signatures: Optional[set[str]] = None,
) -> List[Dict[str, Any]]:
    existing_signatures = existing_signatures or set()
    targets = _family_targets(total)
    samples: List[Dict[str, Any]] = []
    local_signatures: set[str] = set()

    for family, target in targets.items():
        attempts = 0
        while sum(1 for sample in samples if (sample["metadata"] or {}).get("family") == family) < target:
            sample = builder.build_sample(family)
            sig = _signature(sample)
            attempts += 1
            if sig in existing_signatures or sig in local_signatures:
                if attempts > target * 40:
                    raise RuntimeError(f"Too many duplicate generations for family {family}")
                continue
            samples.append(sample)
            local_signatures.add(sig)
    return samples


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")


def _summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    family_counts = Counter()
    component_counts = Counter()
    navigation_counts = Counter()
    lengths = []
    for row in rows:
        metadata = row.get("metadata") or {}
        family_counts[metadata.get("family") or "unknown"] += 1
        if row.get("messages"):
            try:
                assistant = json.loads(row["messages"][-1]["content"])
            except Exception:
                continue
            component_counts[assistant.get("component") or "unknown"] += 1
            navigation_counts[(assistant.get("navigation") or {}).get("type") or "unknown"] += 1
            lengths.append(sum(len(msg.get("content") or "") for msg in row["messages"]))
    avg_len = sum(lengths) / len(lengths) if lengths else 0
    return {
        "num_rows": len(rows),
        "family_counts": dict(sorted(family_counts.items())),
        "component_counts": dict(sorted(component_counts.items())),
        "navigation_counts": dict(sorted(navigation_counts.items())),
        "avg_char_length": round(avg_len, 2),
        "max_char_length": max(lengths) if lengths else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Canvas train/test datasets")
    parser.add_argument("--catalog", type=Path, default=config.CATALOG_PATH, help="Path to product catalog JSON")
    parser.add_argument("--seed-logs", type=Path, default=config.SEED_LOGS_PATH, help="Path to seed logs JSONL")
    parser.add_argument("--train-output", type=Path, default=config.TRAIN_DATASET_PATH, help="Train dataset output")
    parser.add_argument("--test-output", type=Path, default=config.TEST_DATASET_PATH, help="Test dataset output")
    parser.add_argument("--all-output", type=Path, default=config.ALL_DATASET_PATH, help="Combined dataset output")
    parser.add_argument("--summary-output", type=Path, default=config.DATASET_SUMMARY_PATH, help="Dataset summary JSON")
    parser.add_argument("--train-size", type=int, default=config.TRAIN_TARGET_SIZE, help="Number of train samples")
    parser.add_argument("--test-size", type=int, default=config.TEST_TARGET_SIZE, help="Number of test samples")
    parser.add_argument("--seed", type=int, default=config.DATASET_SEED, help="Random seed")
    args = parser.parse_args()

    products = load_catalog(args.catalog)
    catalog_by_sku = {product.sku: product for product in products}
    seed_examples = load_seed_examples(args.seed_logs, catalog_by_sku)

    if len(seed_examples) > args.train_size:
        raise ValueError("Seed examples exceed requested train size")

    train_builder = DatasetBuilder(products, split="train", seed=args.seed)
    synthetic_train = _generate_split(
        builder=train_builder,
        total=args.train_size - len(seed_examples),
        existing_signatures={_signature(sample) for sample in seed_examples},
    )
    train_rows = seed_examples + synthetic_train

    all_train_signatures = {_signature(sample) for sample in train_rows}
    test_builder = DatasetBuilder(products, split="test", seed=args.seed + 10_000)
    test_rows = _generate_split(
        builder=test_builder,
        total=args.test_size,
        existing_signatures=all_train_signatures,
    )

    _write_jsonl(args.train_output, train_rows)
    _write_jsonl(args.test_output, test_rows)
    _write_jsonl(args.all_output, train_rows + test_rows)

    summary = {
        "catalog_path": str(args.catalog),
        "seed_logs_path": str(args.seed_logs),
        "train": _summarize(train_rows),
        "test": _summarize(test_rows),
        "all": _summarize(train_rows + test_rows),
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
