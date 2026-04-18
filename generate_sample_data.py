import os
import random
from PIL import Image, ImageDraw, ImageFont

WORDS = ["hello", "world", "deep", "learning", "computer", "vision", "sequence", "models",
         "artificial", "intelligence", "neural", "network", "image", "processing", "dataset",
         "training", "testing", "accuracy", "loss", "optimization", "kaggle", "project"]

def generate_samples(num_samples=1000):
    output_dir = "./data/images"
    txt_file = "./data/words.txt"
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Try to load a nice font, or fallback to default
    try:
        # Commonly available fonts
        font = ImageFont.truetype("Arial.ttf", 24)
    except IOError:
        font = ImageFont.load_default()
        
    print(f"Generating {num_samples} sample images...")
    
    with open(txt_file, "w") as f:
        for i in range(num_samples):
            word = random.choice(WORDS)
            # Add some variations like caps
            if random.random() > 0.5:
                word = word.capitalize()
                
            # Create a blank white image
            img = Image.new('L', (128, 32), color=255)
            d = ImageDraw.Draw(img)
            
            # Position the text randomly slightly
            x_offset = random.randint(2, 15)
            y_offset = random.randint(2, 10)
            
            d.text((x_offset, y_offset), word, fill=0, font=font)
            
            # Add some light noise
            for _ in range(30):
                x = random.randint(0, 127)
                y = random.randint(0, 31)
                img.putpixel((x, y), random.randint(0, 100))
                
            # Save the image
            filename = f"sample_{i}.png"
            img.save(os.path.join(output_dir, filename))
            
            # Append entry to words.txt
            f.write(f"{filename} {word}\n")
            
    print(f"Sample data generated in {output_dir}")
    print(f"Annotations saved to {txt_file}")

if __name__ == "__main__":
    generate_samples()
