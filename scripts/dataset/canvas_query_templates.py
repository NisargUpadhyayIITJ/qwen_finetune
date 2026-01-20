"""Canvas query templates for generating diverse training samples.

This module contains templates for Canvas LLM fine-tuning across two domains:
- Electronics (Sony TVs and Soundbars)
- Beauty (Skincare, Haircare, Fragrance, Makeup)
"""

import random
from typing import Dict, List, Any, Optional

# =============================================================================
# BASE TEMPLATES (Domain-Agnostic)
# =============================================================================

DISCOVERY_BASE = [
    "show me {category} products",
    "what {product_type} do you have",
    "browse {category}",
    "looking for {product_type}",
    "show me more options",
    "what else do you have",
    "show me products from {brand}",
    "affordable {product_type}",
    "premium {category} options",
    "what's on sale",
    "bestsellers",
    "new arrivals",
    "show me {feature} products",
    "popular {product_type}",
    "top rated {category}",
    "what do you recommend",
    "any deals on {product_type}",
    "show me trending products",
    "I want to browse {category}",
    "let me see all {product_type}",
]

DEEP_DIVE_BASE = [
    "tell me about this one",
    "more info on this product",
    "what's the price",
    "more details please",
    "tell me about the {nth} one",
    "I'm interested in this one",
    "what can you tell me about this",
    "focus on this product",
    "expand on that",
    "give me details",
    "how much is this",
    "price of this one",
    "tell me more",
    "what about this product",
    "zoom in on this",
]

SOCIAL_PROOF_BASE = [
    "show me the reviews",
    "what are people saying",
    "customer reviews",
    "what's the rating",
    "is this highly rated",
    "any negative reviews",
    "what don't people like",
    "pros and cons",
    "show me customer photos",
    "real customer pictures",
    "how many stars",
    "read me reviews",
    "what's the feedback",
    "customer opinions",
    "is this worth it",
    "do people like this",
]

COMPARISON_BASE = [
    "compare this with the last one",
    "what's the difference between these two",
    "which is better",
    "compare prices",
    "help me decide between these",
    "compare the first and second",
    "put these side by side",
    "which should I choose",
    "compare these options",
    "difference between them",
    "which one is better value",
    "compare my options",
    "help me choose",
]

FEATURE_BASE = [
    "what features does this have",
    "key features",
    "special features",
    "what makes this special",
    "unique features",
]

# =============================================================================
# ELECTRONICS TEMPLATES
# =============================================================================

ELECTRONICS_DISCOVERY = [
    # Size-based
    "show me {screen_size} inch TVs",
    "{screen_size} inch televisions",
    "TVs around {screen_size} inches",
    "looking for a {screen_size} inch TV",
    "what {screen_size} inch options do you have",
    
    # Display type
    "{display_type} TVs",
    "show me {display_type} televisions",
    "looking for {display_type} options",
    "any {display_type} TVs",
    
    # Series-specific
    "show me {series}",
    "{series} options",
    "all {series} products",
    "looking for {series}",
    "what {series} models are there",
    
    # Feature-based
    "gaming TVs",
    "TVs for gaming",
    "best TV for PS5",
    "TVs with {picture_feature}",
    "TVs with {sound_feature}",
    "{smart_feature} compatible TVs",
    "4K TVs",
    "HDR TVs",
    "Dolby Vision TVs",
    "TVs with good sound",
    
    # Soundbar discovery
    "show me soundbars",
    "soundbars for TV",
    "Dolby Atmos soundbars",
    "home theater systems",
    "soundbars under ${price}",
    "wireless soundbars",
    "soundbar options",
    "best soundbars",
    
    # Year/model
    "2025 models",
    "latest BRAVIA TVs",
    "newest Sony TVs",
    "new TV models",
    
    # Room/use-case
    "TV for living room",
    "bedroom TV",
    "TV for bright room",
    "movie watching TV",
    "TV for sports",
    "TV for small room",
    "TV for large room",
]

ELECTRONICS_DEEP_DIVE = [
    # Specs
    "what sizes does this come in",
    "how many HDMI ports",
    "what are the dimensions",
    "how heavy is this",
    "what's the resolution",
    "refresh rate",
    "panel type",
    "screen size options",
    
    # Setup
    "what's in the box",
    "does it come with a stand",
    "wall mount compatible",
    "VESA mount size",
    "how do I set this up",
    "installation options",
    "stand options",
    
    # Connectivity
    "can I connect my soundbar",
    "Bluetooth support",
    "WiFi capabilities",
    "AirPlay support",
    "how many USB ports",
    "eARC support",
    "HDMI 2.1 ports",
    
    # Use case
    "is this good for gaming",
    "good for movies",
    "bright room performance",
    "how's the HDR",
    "black levels",
    "viewing angles",
    "motion handling",
    
    # Technical
    "how's the picture quality",
    "sound quality",
    "what processor does this have",
    "smart features",
    "local dimming zones",
    "peak brightness",
]

ELECTRONICS_SOCIAL_PROOF = [
    "what do gamers say",
    "reviews from movie lovers",
    "picture quality reviews",
    "sound quality feedback",
    "any issues reported",
    "common complaints",
    "reliability reviews",
    "customer setup experience",
    "gaming performance reviews",
    "HDR reviews",
    "what do owners say",
    "long term reviews",
]

ELECTRONICS_COMPARISON = [
    "compare {screen_size} inch versions",
    "{display_type} vs {display_type2}",
    "{series} vs {series2}",
    "compare the gaming features",
    "picture quality comparison",
    "sound comparison",
    "which is better for gaming",
    "which is better for movies",
    "price difference",
    "compare with the soundbar",
    "which size should I get",
    "OLED vs Mini LED",
    "compare screen sizes",
    "55 vs 65 inch",
    "65 vs 75 inch",
]

ELECTRONICS_FEATURES = [
    # Picture
    "tell me about {picture_feature}",
    "what is XR Processor",
    "explain Mini LED",
    "Dolby Vision support",
    "HDR capabilities",
    "color accuracy",
    "brightness levels",
    "what is Triluminos",
    "local dimming explained",
    "OLED technology",
    
    # Sound
    "{sound_feature} explained",
    "speaker configuration",
    "Dolby Atmos support",
    "soundbar compatibility",
    "built-in speakers",
    "audio features",
    "3D surround sound",
    
    # Gaming
    "gaming features",
    "PS5 features",
    "input lag",
    "VRR support",
    "4K 120Hz",
    "HDMI 2.1 features",
    "game mode",
    "ALLM support",
    "Auto HDR Tone Mapping",
    
    # Smart
    "smart features",
    "voice control",
    "streaming apps",
    "Google TV features",
    "Alexa support",
    "Apple AirPlay",
    "Chromecast built-in",
    
    # Design
    "stand options",
    "wall mounting",
    "cable management",
    "how thin is it",
    "bezel size",
]

# =============================================================================
# BEAUTY TEMPLATES
# =============================================================================

BEAUTY_DISCOVERY = [
    # Category browsing
    "show me {skincare_type}",
    "looking for {haircare_type}",
    "browse all {category}",
    "{product_type} options",
    
    # Concern-based
    "products for {hair_concern}",
    "something for {skin_concern}",
    "help with {concern}",
    "treatment for {concern}",
    "{product_type} for {concern}",
    "best for {concern}",
    "anything for {concern}",
    
    # Ingredient-based
    "products with {ingredient}",
    "{ingredient} {product_type}",
    "serums with {ingredient}",
    "{ingredient} products",
    "looking for {ingredient}",
    
    # Feature-based
    "{beauty_feature} {product_type}",
    "vegan {product_type}",
    "cruelty-free options",
    "fragrance-free {product_type}",
    "clean beauty products",
    "sulfate-free {product_type}",
    "paraben-free options",
    "organic {product_type}",
    
    # Hair type
    "products for {hair_type}",
    "{product_type} for curly hair",
    "best for {hair_type}",
    "{hair_type} products",
    "curly hair products",
    "products for frizzy hair",
    
    # Skin type
    "products for {skin_type} skin",
    "{product_type} for oily skin",
    "moisturizer for dry skin",
    "sensitive skin products",
    "{skin_type} skin options",
    
    # Brand browsing
    "show me {brand}",
    "everything from {brand}",
    "{brand} products",
    "looking for {brand}",
    
    # Gift/occasion
    "gift ideas",
    "travel-size products",
    "mini sets",
    "gift sets",
    "sampler sets",
    "holiday gifts",
    
    # Price-based
    "products under ${price}",
    "budget-friendly {product_type}",
    "luxury {category}",
    "affordable options",
    "high-end {product_type}",
]

BEAUTY_DEEP_DIVE = [
    # Ingredients
    "what's in this",
    "ingredients",
    "key ingredients",
    "does this have {ingredient}",
    "ingredient list",
    "what are the active ingredients",
    
    # Usage
    "how do I use this",
    "application instructions",
    "how often should I use this",
    "morning or night",
    "how to apply",
    "directions",
    "usage instructions",
    
    # Suitability
    "suitable for {skin_type} skin",
    "good for {hair_type} hair",
    "will this work for {concern}",
    "is this for my skin type",
    "safe for sensitive skin",
    "good for color-treated hair",
    
    # Size/variants
    "what sizes available",
    "any travel size",
    "other shades",
    "color options",
    "shade range",
    "different sizes",
    
    # Specifics
    "is this {beauty_feature}",
    "sulfate-free?",
    "paraben-free?",
    "fragrance",
    "scent",
    "how long does it last",
    "shelf life",
    "expiration",
    "texture",
    "finish",
]

BEAUTY_SOCIAL_PROOF = [
    "results",
    "does it actually work",
    "before and after photos",
    "how long to see results",
    "reviews from {hair_type} users",
    "reviews for {skin_type} skin",
    "any allergic reactions reported",
    "scent reviews",
    "texture reviews",
    "does this work for {concern}",
    "customer results",
    "transformation photos",
    "real results",
]

BEAUTY_COMPARISON = [
    "compare with {brand} version",
    "cheaper alternative",
    "which is more hydrating",
    "compare ingredients",
    "which is better for {concern}",
    "compare the {product_type}s",
    "drugstore vs luxury",
    "regular vs travel size",
    "which one for {skin_type} skin",
    "which is more lightweight",
    "compare textures",
    "similar products",
    "alternatives",
]

BEAUTY_FEATURES = [
    # Ingredients
    "{ingredient} benefits",
    "what does {ingredient} do",
    "how {ingredient} works",
    "why {ingredient}",
    
    # Product features
    "hydrating properties",
    "anti-aging benefits",
    "how it helps with {concern}",
    "brightening effects",
    "moisturizing benefits",
    
    # Certifications
    "is this vegan",
    "cruelty-free certification",
    "clean beauty",
    "sustainability",
    "eco-friendly packaging",
    
    # Hair-specific
    "heat protection",
    "color protection",
    "bond building technology",
    "damage repair",
    "frizz control",
    
    # Skin-specific
    "barrier repair",
    "exfoliation level",
    "SPF protection",
    "non-comedogenic",
    "oil control",
]

# =============================================================================
# FILL VALUES
# =============================================================================

ELECTRONICS_FILL_VALUES = {
    "category": ["Sony TV", "Soundbars"],
    "product_type": ["TV", "television", "BRAVIA", "soundbar", "home theater"],
    "brand": ["Sony"],
    "series": ["BRAVIA 2", "BRAVIA 3", "BRAVIA 5", "BRAVIA 7", "BRAVIA 8", "BRAVIA 9",
               "BRAVIA Theater Bar", "BRAVIA Theater Quad", "BRAVIA Theater System"],
    "screen_size": ["43", "50", "55", "65", "75", "77", "83", "85"],
    "display_type": ["Mini LED", "OLED", "QD-OLED", "LED", "Full Array LED"],
    "display_type2": ["Mini LED", "OLED", "LED"],
    "series2": ["BRAVIA 5", "BRAVIA 7", "BRAVIA 9"],
    "picture_feature": ["XR Processor", "Dolby Vision", "HDR", "4K", "Mini LED",
                        "local dimming", "Triluminos", "motion clarity"],
    "sound_feature": ["Dolby Atmos", "DTS:X", "Acoustic Multi-Audio", "3D surround",
                      "Voice Zoom", "Acoustic Center Sync"],
    "smart_feature": ["Google TV", "AirPlay", "Alexa", "Chromecast"],
    "price": ["500", "1000", "1500", "2000", "3000"],
    "nth": ["first", "second", "third", "1st", "2nd", "3rd"],
    "feature": ["gaming", "Dolby Vision", "4K", "smart", "premium"],
}

BEAUTY_FILL_VALUES = {
    "category": ["Skincare", "Haircare", "Fragrance", "Makeup", "Bath & Body"],
    "product_type": ["serum", "cream", "cleanser", "moisturizer", "shampoo",
                     "conditioner", "mask", "oil", "treatment", "toner", "essence"],
    "skincare_type": ["serums", "moisturizers", "cleansers", "masks", "toners",
                      "eye creams", "treatments", "exfoliators", "sunscreens"],
    "haircare_type": ["shampoos", "conditioners", "hair masks", "hair oils",
                      "leave-in treatments", "styling products", "scalp treatments"],
    "brand": ["The Ordinary", "Drunk Elephant", "Kérastase", "Oribe", "Moroccanoil",
              "Briogeo", "CLINIQUE", "Fenty Beauty", "Paula's Choice", "Dermalogica"],
    "ingredient": ["Hyaluronic Acid", "Vitamin C", "Niacinamide", "Retinol",
                   "Salicylic Acid", "Glycolic Acid", "Peptides", "Ceramides",
                   "Caffeine", "Squalane", "AHA", "BHA"],
    "concern": ["dryness", "frizz", "acne", "aging", "dark spots", "redness",
                "fine lines", "pores", "oily skin", "damage", "thinning hair"],
    "hair_concern": ["frizz", "dryness", "damage", "color fading", "thinning",
                     "oily scalp", "dandruff", "breakage", "split ends"],
    "skin_concern": ["dryness", "acne", "aging", "dark spots", "redness",
                     "uneven texture", "pores", "dark circles", "dullness"],
    "hair_type": ["curly hair", "straight hair", "wavy hair", "coily hair",
                  "fine hair", "thick hair", "all hair types"],
    "skin_type": ["oily", "dry", "combination", "sensitive", "normal"],
    "beauty_feature": ["vegan", "cruelty-free", "fragrance-free", "sulfate-free",
                       "paraben-free", "clean", "organic", "hydrating"],
    "price": ["25", "50", "75", "100"],
    "nth": ["first", "second", "third", "1st", "2nd", "3rd"],
    "feature": ["hydrating", "anti-aging", "brightening", "soothing", "nourishing"],
}

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_templates(domain: str, intent: str) -> List[str]:
    """Get merged templates for a domain and intent."""
    base_map = {
        "discovery": DISCOVERY_BASE,
        "deep_dive": DEEP_DIVE_BASE,
        "social_proof": SOCIAL_PROOF_BASE,
        "comparison": COMPARISON_BASE,
        "feature": FEATURE_BASE,
    }
    
    electronics_map = {
        "discovery": ELECTRONICS_DISCOVERY,
        "deep_dive": ELECTRONICS_DEEP_DIVE,
        "social_proof": ELECTRONICS_SOCIAL_PROOF,
        "comparison": ELECTRONICS_COMPARISON,
        "feature": ELECTRONICS_FEATURES,
    }
    
    beauty_map = {
        "discovery": BEAUTY_DISCOVERY,
        "deep_dive": BEAUTY_DEEP_DIVE,
        "social_proof": BEAUTY_SOCIAL_PROOF,
        "comparison": BEAUTY_COMPARISON,
        "feature": BEAUTY_FEATURES,
    }
    
    base = base_map.get(intent, [])
    domain_specific = electronics_map.get(intent, []) if domain == "electronics" else beauty_map.get(intent, [])
    
    return base + domain_specific


def get_fill_values(domain: str) -> Dict[str, List[str]]:
    """Get fill values for a domain."""
    return ELECTRONICS_FILL_VALUES if domain == "electronics" else BEAUTY_FILL_VALUES


def fill_template(template: str, fill_values: Dict[str, List[str]], 
                  product: Optional[Dict[str, Any]] = None) -> str:
    """Fill a template with random or product-specific values."""
    result = template
    
    # Use product data if available
    if product:
        if "{brand}" in result and product.get("brand"):
            result = result.replace("{brand}", product["brand"])
        if "{category}" in result and product.get("category"):
            result = result.replace("{category}", product["category"])
    
    # Fill remaining placeholders with random values
    for key, values in fill_values.items():
        placeholder = f"{{{key}}}"
        while placeholder in result:
            result = result.replace(placeholder, random.choice(values), 1)
    
    return result


def get_random_template(domain: str, intent: str) -> str:
    """Get a random template for a domain and intent."""
    templates = get_templates(domain, intent)
    return random.choice(templates) if templates else ""


__all__ = [
    "get_templates",
    "get_fill_values", 
    "fill_template",
    "get_random_template",
    "ELECTRONICS_FILL_VALUES",
    "BEAUTY_FILL_VALUES",
]
