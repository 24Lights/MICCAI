import time

def countdown_generator():
    print("🚀 Generator started!")
    
    print("👉 Processing item 1...")
    yield "Three"  # Pauses here and returns "Three"
    
    print("👉 Processing item 2...")
    yield "Two"    # Pauses here and returns "Two"
    
    print("👉 Processing item 3...")
    yield "One"    # Pauses here and returns "One"
    
    print("🏁 Generator finished!")

# 1. Create the generator object (This does NOT run the code inside yet)
counter = countdown_generator()

print("--- Starting the loop ---")

# 2. Iterate through the generator
for item in counter:
    print(f"📦 Received from generator: {item}")
    print("---------------------------------")
    # time.sleep(1) # Simulates doing some work with the received item
