import os
import cv2
import zipfile
import numpy as np
from tqdm import tqdm

def process_dataset(zip_path, words_txt_path, output_images_dir, output_txt_path):
    os.makedirs(output_images_dir, exist_ok=True)
    
    # 1. Parse the words_new.txt file
    # We will group words by their parent form to avoid opening the same form from the zip multiple times.
    form_to_words = {}
    
    print("Parsing words metadata...")
    with open(words_txt_path, 'r') as f:
        lines = f.readlines()
        
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
            
        parts = line.split(' ')
        # Sometimes there's an extra 'num_components' field, so we just take from the end and start
        if len(parts) >= 9:
            word_id = parts[0]
            status = parts[1]
            if status != 'ok':
                continue
                
            # form ID is first two parts of word_id
            id_parts = word_id.split('-')
            form_id = f"{id_parts[0]}-{id_parts[1]}"
            
            x, y, w, h = int(parts[3]), int(parts[4]), int(parts[5]), int(parts[6])
            
            # Transcription might contain spaces if not clean, but normally it's the 9th element+
            transcription = "".join(parts[8:])
            
            if form_id not in form_to_words:
                form_to_words[form_id] = []
                
            form_to_words[form_id].append({
                "word_id": word_id,
                "x": x, "y": y, "w": w, "h": h,
                "transcription": transcription
            })

    output_lines = []
    
    print(f"Extracting and cropping words for {len(form_to_words)} forms...")
    # 2. Extract forms from zip and crop words
    with zipfile.ZipFile(zip_path, 'r') as archive:
        # Build a mapping of form_id -> zip path
        form_zip_paths = {}
        for info in archive.infolist():
            if info.filename.endswith('.png'):
                # Data inside kaggle zip is like data/000/a01-000u.png
                base = os.path.basename(info.filename)
                f_id = base.replace('.png', '')
                form_zip_paths[f_id] = info.filename
                
        # Iterate over forms that have words
        for form_id, words in tqdm(form_to_words.items(), desc="Processing forms"):
            if form_id not in form_zip_paths:
                continue
                
            # Read image directly from zip
            img_data = archive.read(form_zip_paths[form_id])
            img_np = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(img_np, cv2.IMREAD_GRAYSCALE)
            
            if img is None:
                continue
                
            for word in words:
                x, y, w, h = word['x'], word['y'], word['w'], word['h']
                
                # Boundary checks
                img_h, img_w = img.shape
                x = max(0, x)
                y = max(0, y)
                x_end = min(img_w, x + w)
                y_end = min(img_h, y + h)
                
                word_crop = img[y:y_end, x:x_end]
                
                if word_crop.shape[0] > 0 and word_crop.shape[1] > 0:
                    filename = f'{word["word_id"]}.png'
                    save_path = os.path.join(output_images_dir, filename)
                    cv2.imwrite(save_path, word_crop)
                    
                    # Append line for simple words.txt format
                    output_lines.append(f"{filename} {word['transcription']}\n")
                    
    # 3. Write out simple format words.txt for train.py
    with open(output_txt_path, 'w') as f:
        f.writelines(output_lines)
        
    print(f"Successfully processed {len(output_lines)} words into {output_images_dir}!")
    print(f"Created unified labels file at {output_txt_path}")

if __name__ == "__main__":
    process_dataset(
        zip_path="archive (1).zip",
        words_txt_path="data/words_new.txt",
        output_images_dir="data/images",
        output_txt_path="data/words.txt"
    )
