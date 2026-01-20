"""FAQ question templates for faq_knowledge_base_retriever samples."""

FAQ_QUESTIONS = [
    # Shipping & Delivery
    "what's your shipping policy",
    "how long does shipping take",
    "do you offer free shipping",
    "what are the shipping options",
    "can you ship internationally",
    "how much is express shipping",
    "when will my order arrive",
    "do you ship to my country",
    "tracking information for my order",
    "my package hasn't arrived yet",
    "order still shows processing",
    "can I change my shipping address",
    
    # Returns & Refunds
    "what's your return policy",
    "how do I return an item",
    "can I get a refund",
    "return window for products",
    "how long do refunds take",
    "can I exchange a product",
    "I received a damaged item",
    "wrong item was delivered",
    "do you accept returns on opened products",
    "how to initiate a return",
    "refund not received yet",
    "return shipping cost",
    
    # Payment Issues
    "what payment methods do you accept",
    "my payment was declined",
    "can I pay with PayPal",
    "do you accept Apple Pay",
    "credit card not working",
    "payment processing error",
    "can I use multiple payment methods",
    "billing address issue",
    "double charged for order",
    "pending charge on my card",
    "do you offer payment plans",
    "gift card balance check",
    
    # Account & Login
    "how do I create an account",
    "forgot my password",
    "can't log into my account",
    "how to reset password",
    "change my email address",
    "update account information",
    "delete my account",
    "two-factor authentication",
    "account security",
    "merge duplicate accounts",
    "rewards points balance",
    "loyalty program details",
    
    # Order Issues
    "how to track my order",
    "cancel my order",
    "modify my order",
    "order confirmation not received",
    "order status says processing",
    "can I add items to existing order",
    "out of stock item in cart",
    "backorder information",
    "pre-order details",
    "order history",
    
    # Product Information
    "what is salicylic acid",
    "what is retinol",
    "what is hyaluronic acid",
    "what is niacinamide",
    "what is vitamin c good for",
    "is this product safe for pregnancy",
    "cruelty-free products",
    "vegan products available",
    "gluten-free cosmetics",
    "paraben-free products",
    "how long do products last",
    "product expiration date",
    "how to store products",
    "product shelf life",
    
    # Technical Support
    "website not loading",
    "app keeps crashing",
    "can't add to cart",
    "checkout not working",
    "promo code not applying",
    "discount not showing",
    "page error on checkout",
    "mobile app issues",
    
    # General Policies
    "price match policy",
    "rewards program",
    "referral program",
    "sample policy",
    "gift wrapping available",
    "subscription box information",
    "auto-replenish program",
    "VIP membership benefits",
    "birthday discount",
    "student discount",
    "military discount",
    "first order discount",
    
    # Store Information
    "store locations near me",
    "store hours",
    "in-store pickup",
    "curbside pickup",
    "appointment booking",
    "beauty services available",
    "consultation booking",
    
    # Recommendations
    "how does the recommendation system work",
    "why was this recommended to me",
    "personalized recommendations",
    "skin type quiz",
    "shade matching help",
    "color match assistance",
    "fragrance finder",
    "routine builder",
]

# Variations with context
FAQ_WITH_CONTEXT = [
    "about the return policy",
    "regarding shipping",
    "question about my order",
    "help with my account",
    "issue with payment",
    "need help with returns",
    "shipping information please",
    "can you explain the loyalty program",
    "tell me about free samples",
    "how does rewards work",
]


def get_random_faq_question() -> str:
    """Get a random FAQ question."""
    import random
    all_questions = FAQ_QUESTIONS + FAQ_WITH_CONTEXT
    return random.choice(all_questions)
