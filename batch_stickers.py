from vox_engine import VoxEngine

# 1. Initialize
engine = VoxEngine()
engine.load_model()

# 2. Define your batch
# (Filename, Text to Speak)
tasks = [
    ("chef_spicy.wav", "Add more spicy! 加辣!"),
    ("chef_cold.wav", "Winnipeg is freezing today. 温尼伯太冷了。"),
    ("chef_welcome.wav", "Welcome to my kitchen. 欢迎光临。")
]

# 3. Reference Settings
ref_wav = "reference.wav"
ref_text = "Hello! Hello! This is Nico Speaking. 我是加拿大大厨师。"

# 4. Run Loop
print(f"\n--- Starting Batch of {len(tasks)} files ---")
for filename, text in tasks:
    engine.generate(
        text=text,
        ref_wav=ref_wav,
        ref_text=ref_text,
        output_file=filename
    )

print("\n✅ Batch Complete!")