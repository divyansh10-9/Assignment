import json
import random
import os
from faker import Faker

# Initialize Faker
fake = Faker()

# ---------------------------------------------------------
# 1. Noisy Text Helpers
# ---------------------------------------------------------
def digit_to_word(digit):
    mapping = {
        '0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four',
        '5': 'five', '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine'
    }
    return mapping.get(digit, digit)

def noisify_digits(text_seq):
    """Converts '123' -> 'one two three'"""
    return " ".join([digit_to_word(c) for c in text_seq if c.isdigit()])

def noisify_email(email):
    """Converts 'john.doe@test.com' -> 'john dot doe at test dot com'"""
    email = email.lower()
    email = email.replace("@", " at ").replace(".", " dot ")
    return email

def noisify_date(date_obj):
    """Converts date object to spoken format like 'january first twenty twenty two'"""
    # Simple approximation for STT date formats
    return date_obj.strftime("%B %d %Y").lower()

# ---------------------------------------------------------
# 2. Entity Generators
#    Each returns (noisy_text, label)
# ---------------------------------------------------------
def get_credit_card():
    # STT often spaces out digits: "four one one one..."
    cc = fake.credit_card_number()
    return noisify_digits(cc), "CREDIT_CARD"

def get_phone():
    phone = "".join([d for d in fake.phone_number() if d.isdigit()])[:10] # Limit to 10 digits
    return noisify_digits(phone), "PHONE"

def get_email():
    return noisify_email(fake.email()), "EMAIL"

def get_person():
    return fake.name().lower(), "PERSON_NAME"

def get_date():
    return noisify_date(fake.date_object()), "DATE"

def get_city():
    return fake.city().lower(), "CITY"

def get_location():
    # Using states/addresses as generic locations
    return fake.state().lower(), "LOCATION"

# ---------------------------------------------------------
# 3. Sentence Templates
# ---------------------------------------------------------
# Templates allow us to build sentences dynamically. 
# We use placeholders {0}, {1} to insert entities later.
TEMPLATES = [
    ("my name is {0}", [get_person]),
    ("please contact me at {0}", [get_email]),
    ("call me on {0}", [get_phone]),
    ("i live in {0}", [get_city]),
    ("i am traveling to {0}", [get_location]),
    ("my credit card is {0}", [get_credit_card]),
    ("the date is {0}", [get_date]),
    ("my details are {0} and my email is {1}", [get_person, get_email]),
    ("send the money to {0} at {1}", [get_person, get_location]),
    ("verify card {0} for {1}", [get_credit_card, get_person]),
    ("born on {0} in {1}", [get_date, get_city]),
    ("reach {0} at {1}", [get_person, get_phone])
]

def generate_record(record_id):
    template, generators = random.choice(TEMPLATES)
    
    # Generate entity data
    entities_data = [gen() for gen in generators] # list of (text, label)
    
    # Construct the full text and track offsets
    parts = template.split("{") # simplistic split by placeholder start
    
    full_text = ""
    json_entities = []
    
    # Reconstruct string
    # This logic assumes templates like "text {0} text {1} text"
    current_idx = 0
    
    # Split template by placeholders to rebuild linearly
    # Example: "my name is {0} and email is {1}" 
    # -> chunks: ["my name is ", "0} and email is ", "1}"]
    
    # A safer way to build:
    # 1. Format the string with placeholders first to get structure? No, harder to track indices.
    # 2. Build linearly.
    
    base_text = template
    sorted_entities = []
    
    # We replace placeholders {0}, {1} etc one by one
    # But we must do it safely. Let's assume strict {0}, {1} ordering for simplicity in this script
    # or just build a manual list of string segments.
    
    # Let's use a robust replace strategy:
    # We will format the string, but we need to know the length of the inserted segments.
    
    # Step 1: Generate all replacement strings
    replacements = [d[0] for d in entities_data]
    
    # Step 2: Find positions of {0}, {1}... in the raw template
    # We'll construct the final string segment by segment
    
    # simplified: Just use Python's format, but we need to calculate start/end based on len
    # This is tricky. Let's try a segment builder approach.
    
    segments = []
    raw_parts = template.split('}') # Split after placeholders
    
    final_text = ""
    entity_idx = 0
    
    for part in raw_parts:
        if "{" in part:
            pre_text, placeholder_num = part.split('{')
            
            # Add pre-text
            final_text += pre_text
            
            if entity_idx < len(entities_data):
                entity_text, entity_label = entities_data[entity_idx]
                start = len(final_text)
                final_text += entity_text
                end = len(final_text)
                
                json_entities.append({
                    "start": start,
                    "end": end,
                    "label": entity_label
                })
                entity_idx += 1
        else:
            # Tail end of string
            final_text += part

    return {
        "id": f"utt_{record_id:04d}",
        "text": final_text.strip(), # No punctuation at end usually for STT
        "entities": json_entities
    }

# ---------------------------------------------------------
# 4. Main Execution
# ---------------------------------------------------------
def main():
    os.makedirs("data", exist_ok=True)
    
    # Generate Train (800)
    with open("data/train.jsonl", "w") as f:
        for i in range(800):
            record = generate_record(i)
            f.write(json.dumps(record) + "\n")
            
    # Generate Dev (200)
    with open("data/dev.jsonl", "w") as f:
        for i in range(200):
            record = generate_record(800 + i)
            f.write(json.dumps(record) + "\n")

    print("Successfully generated data/train.jsonl (800) and data/dev.jsonl (200)")

if __name__ == "__main__":
    main()