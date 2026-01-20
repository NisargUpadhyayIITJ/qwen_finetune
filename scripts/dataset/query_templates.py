"""Query templates for generating diverse training samples."""

import random
from typing import List, Dict, Any

# Templates for product_knowledge_base_retriever (new product search)
PRODUCT_SEARCH_TEMPLATES = [
    # Direct product requests
    "show me some {category} products",
    "I'm looking for {product_type}",
    "can you recommend {adjective} {product_type}",
    "I need a good {product_type} for {skin_concern}",
    "what {product_type} do you have",
    "find me {product_type}",
    "do you have any {adjective} {product_type}",
    "I want to buy {product_type}",
    "suggest some {product_type} please",
    "looking for {product_type} recommendations",
    
    # Feature-based searches
    "show me {feature} products",
    "I need something {feature}",
    "can you find {feature} {product_type}",
    "looking for {feature} {category} items",
    "I want {feature} {product_type}",
    
    # Concern-based searches
    "what's good for {skin_concern}",
    "I have {skin_concern}, what do you recommend",
    "help me find something for {skin_concern}",
    "need {product_type} for {skin_concern}",
    "my {body_part} is {condition}, what should I use",
    
    # Brand searches
    "show me products from {brand}",
    "do you have {brand} {product_type}",
    "I love {brand}, what else do they have",
    "any {brand} products available",
    
    # Budget searches
    "show me affordable {product_type}",
    "what's a budget-friendly {product_type}",
    "luxury {product_type} options please",
    "premium {category} products",
    
    # Occasion-based
    "I need {product_type} for a special occasion",
    "gift ideas for {recipient}",
    "travel-size {product_type}",
    "everyday {product_type}",
    
    # Specific attributes
    "cruelty-free {product_type}",
    "vegan {category} products",
    "fragrance-free {product_type}",
    "organic {product_type}",
    "clean beauty {product_type}",
    
    # Comparison requests that need new search
    "what else is similar to {product_type}",
    "alternatives to {product_type}",
    "other options for {product_type}",
]

# Templates for product_detail_refetch (asking about shown product)
DETAIL_REFETCH_TEMPLATES = [
    # Reviews
    "what are the reviews for this",
    "how are the reviews",
    "what do people say about it",
    "is this highly rated",
    "show me reviews",
    "any negative reviews",
    "what are customers saying",
    
    # Price
    "how much is this",
    "what's the price",
    "is this on sale",
    "any discounts",
    "how much does it cost",
    
    # Details
    "tell me more about this one",
    "what are the ingredients",
    "more details please",
    "can you give me more info",
    "what's in it",
    "how do I use this",
    "application instructions",
    
    # Specifics
    "what sizes does it come in",
    "is this available in other shades",
    "what scents are available",
    "how long does it last",
    "is it long-wearing",
    
    # Indexed references
    "tell me about the first one",
    "more info on the second option",
    "what about the third one",
    "I'm interested in the {nth} product",
    
    # Implicit references
    "more about this please",
    "reviews for this one",
    "ingredients list for this",
    "price of this product",
    "is this one good",
]

# Templates for use_history (answer from context)
USE_HISTORY_TEMPLATES = [
    # Acknowledgements
    "yes that sounds good",
    "okay I'll try that",
    "perfect thanks",
    "that works for me",
    "sounds great",
    "alright",
    "cool, thanks",
    "got it",
    "understood",
    "makes sense",
    
    # Confirmations about discussed products
    "so this is good for my skin type",
    "and it's cruelty free right",
    "you said it's long lasting",
    "it's suitable for sensitive skin then",
    "the {feature} one you mentioned",
    
    # Follow-up acknowledgements
    "yes please",
    "sure",
    "yep",
    "yeah",
    "ok thanks",
    "thank you",
    "that's helpful",
    "I see",
    
    # Recap questions
    "so this has {ingredient}",
    "and the price is reasonable",
    "it's from {brand} right",
    "you recommend the {product_type}",
]

# Templates for chitchat
CHITCHAT_TEMPLATES = [
    # Greetings
    "hello",
    "hi there",
    "hey",
    "good morning",
    "good afternoon",
    "good evening",
    "hi",
    "hiya",
    "hello there",
    "hey there",
    
    # Thanks
    "thank you so much",
    "thanks a lot",
    "you're amazing",
    "you're so helpful",
    "appreciate it",
    "thanks for your help",
    "you're the best",
    
    # Small talk
    "how are you",
    "what's up",
    "how's it going",
    "nice to meet you",
    "you're so nice",
    
    # Farewells
    "bye",
    "goodbye",
    "see you later",
    "take care",
    "have a nice day",
    "talk to you soon",
    
    # Random
    "lol",
    "haha",
    "that's funny",
    "wow",
    "cool",
    "nice",
    "awesome",
]

# Templates for history_and_tool (compare old + new)
# These templates compare products from context with new searches
COMPARE_TEMPLATES = [
    # Generic comparison requests
    "compare this with something more affordable",
    "show me cheaper alternatives",
    "what's a more expensive option",
    "compare this to other {product_type}",
    "anything similar but better rated",
    "show me alternatives to this",
    "compare this with {brand} products",
    "what else compares to this",
    "cheaper version of this",
    "luxury alternative to this one",
    "show me similar products from other brands",
    "compare with vegan options",
    "what's different between this and other {product_type}",
    
    # Explicit comparison with previous products
    "can we compare this product with the last one we checked out",
    "compare this with the previous product",
    "how does this compare to the one before",
    "which is better, this one or the last one",
    "compare the current product with the first one",
    "what's the difference between this and the one we saw earlier",
    "can you compare these two products",
    "compare my last two options",
    "how do the last two products compare",
    "which one is better between these two",
    
    # Positional comparisons
    "compare the first and second product",
    "compare the first one with the third",
    "what's the difference between option 1 and option 2",
    "compare product 1 and product 2",
    "which is better, the first or the second",
    "can you compare the first two you showed me",
    
    # Feature-based comparisons
    "compare this with something more hydrating",
    "show me a more long-lasting alternative",
    "compare with cruelty-free options",
    "find me something similar but fragrance-free",
    "compare with organic alternatives",
    
    # Price-based comparisons
    "compare this with something under $30",
    "show me a cheaper alternative to compare",
    "compare with budget-friendly options",
    "what's a more premium version of this",
    
    # Brand comparisons
    "compare this with the {brand} version",
    "how does this compare to other brands",
    "show me the competitor products to compare",
]

# Specific comparison templates that reference exactly 2 products (for smarter SKU selection)
COMPARE_TWO_PRODUCTS_TEMPLATES = [
    "compare this with the previous product",
    "how does this compare to the last one",
    "which is better, this one or the last one",
    "compare these two products",
    "what's the difference between this and the one before",
    "can you compare my last two options",
    "compare the current one with the previous",
    "which of these two is better",
    "difference between this product and the last",
    "compare the one we just saw with this one",
]

# Fill values for templates
ADJECTIVES = [
    "good", "great", "nice", "best", "popular", "trending",
    "highly-rated", "new", "top", "recommended", "gentle", "effective",
    "lightweight", "hydrating", "moisturizing", "nourishing", "soothing",
]

PRODUCT_TYPES = {
    "Skincare": [
        "moisturizer", "serum", "cleanser", "toner", "face mask",
        "eye cream", "sunscreen", "exfoliator", "face oil", "essence",
        "night cream", "day cream", "vitamin c serum", "retinol cream",
        "hyaluronic acid serum", "anti-aging cream", "acne treatment",
    ],
    "Makeup": [
        "foundation", "concealer", "lipstick", "mascara", "eyeshadow",
        "blush", "bronzer", "highlighter", "primer", "setting spray",
        "lip gloss", "lip liner", "eyeliner", "contour kit", "powder",
    ],
    "Haircare": [
        "shampoo", "conditioner", "hair mask", "hair oil", "hair serum",
        "leave-in conditioner", "dry shampoo", "hair spray", "heat protectant",
        "scalp treatment", "hair growth serum", "anti-frizz treatment",
    ],
    "Fragrance": [
        "perfume", "cologne", "body spray", "eau de parfum", "eau de toilette",
        "rollerball perfume", "perfume set", "fragrance sampler",
    ],
    "Bath & Body": [
        "body lotion", "body wash", "hand cream", "body scrub", "body oil",
        "deodorant", "body butter", "soap", "bath bomb", "shower gel",
    ],
}

SKIN_CONCERNS = [
    "dry skin", "oily skin", "acne", "wrinkles", "dark spots",
    "redness", "sensitive skin", "dullness", "pores", "fine lines",
    "dark circles", "uneven skin tone", "dehydration", "aging",
]

FEATURES = [
    "hydrating", "anti-aging", "brightening", "moisturizing", "soothing",
    "mattifying", "long-lasting", "lightweight", "fragrance-free",
    "cruelty-free", "vegan", "organic", "natural", "clean",
]

CONDITIONS = ["dry", "oily", "irritated", "flaky", "dull", "tired"]

BODY_PARTS = ["skin", "face", "hair", "lips", "hands", "scalp"]

RECIPIENTS = ["mom", "friend", "sister", "girlfriend", "wife", "teenager"]

NTH_OPTIONS = ["first", "second", "third", "1st", "2nd", "3rd"]


def fill_template(template: str, product: Dict[str, Any] = None) -> str:
    """Fill a template with random or product-specific values."""
    result = template
    
    category = product.get("category", random.choice(list(PRODUCT_TYPES.keys()))) if product else random.choice(list(PRODUCT_TYPES.keys()))
    
    replacements = {
        "{category}": category.lower(),
        "{product_type}": random.choice(PRODUCT_TYPES.get(category, PRODUCT_TYPES["Skincare"])),
        "{adjective}": random.choice(ADJECTIVES),
        "{feature}": random.choice(FEATURES),
        "{skin_concern}": random.choice(SKIN_CONCERNS),
        "{condition}": random.choice(CONDITIONS),
        "{body_part}": random.choice(BODY_PARTS),
        "{recipient}": random.choice(RECIPIENTS),
        "{nth}": random.choice(NTH_OPTIONS),
        "{brand}": product.get("brand", "a popular brand") if product else "a popular brand",
        "{ingredient}": random.choice(["vitamin C", "retinol", "hyaluronic acid", "niacinamide", "salicylic acid"]),
    }
    
    for key, value in replacements.items():
        result = result.replace(key, value)
    
    return result


def get_random_template(decision_type: str) -> str:
    """Get a random template for a given decision type."""
    template_map = {
        "call_tool__product_knowledge_base_retriever": PRODUCT_SEARCH_TEMPLATES,
        "call_tool__product_detail_refetch": DETAIL_REFETCH_TEMPLATES,
        "use_history": USE_HISTORY_TEMPLATES,
        "chitchat": CHITCHAT_TEMPLATES,
        "history_and_tool__product_knowledge_base_retriever": COMPARE_TEMPLATES,
    }
    templates = template_map.get(decision_type, PRODUCT_SEARCH_TEMPLATES)
    return random.choice(templates)
