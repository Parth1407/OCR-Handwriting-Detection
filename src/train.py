import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import *
from dataset import parse_iam_words, HandwritingDataset, collate_fn
from model import CRNN

def train_model():
    print("Loading data...")
    data_list = parse_iam_words(WORDS_TXT, IMAGES_DIR)
    
    if len(data_list) == 0:
        print("No data found! Please run generate_sample_data.py first to create dummy data.")
        return

    # Split data (80% train, 20% val)
    split_idx = int(len(data_list) * 0.8)
    train_data = data_list[:split_idx]
    val_data = data_list[split_idx:]
    
    train_dataset = HandwritingDataset(train_data, width=IMAGE_WIDTH, height=IMAGE_HEIGHT)
    val_dataset = HandwritingDataset(val_data, width=IMAGE_WIDTH, height=IMAGE_HEIGHT)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    model = CRNN(num_classes=NUM_CLASSES).to(device)
    
    # CTCLoss expects log_probs, targets, input_lengths, target_lengths, and relies on blank_index
    # zero_infinity=True prevents loss from becoming infinite when the sequence is too short
    criterion = nn.CTCLoss(blank=BLANK_INDEX, zero_infinity=True) 
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print("Starting training...")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        loop = tqdm(train_loader, leave=True)
        for images, texts in loop:
            images = images.to(device)
            optimizer.zero_grad()
            
            # Forward pass
            # Output shape: (T, B, C)
            outputs = model(images)
            
            # Prepare targets
            targets = []
            target_lengths = []
            for t in texts:
                encoded = encode_text(t)
                targets.extend(encoded)
                target_lengths.append(len(encoded))
                
            targets = torch.tensor(targets, dtype=torch.long)
            target_lengths = torch.tensor(target_lengths, dtype=torch.long)
            
            # T (Sequence Length) and B (Batch Size)
            T, B, _ = outputs.size()
            # The input sequence lengths for CTC
            input_lengths = torch.full(size=(B,), fill_value=T, dtype=torch.long)
            
            loss = criterion(outputs, targets, input_lengths, target_lengths)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            loop.set_description(f"Epoch [{epoch+1}/{EPOCHS}]")
            loop.set_postfix(loss=loss.item())
            
        # --- Validation Phase ---
        model.eval()
        correct = 0
        total = 0
        
        # We only take a small subset of validation to speed up the loop metrics
        with torch.no_grad():
            for val_images, val_texts in val_loader:
                val_images = val_images.to(device)
                val_outputs = model(val_images)
                
                # Greedy decode prediction
                pred_indices = val_outputs.argmax(dim=2) # Shape: (T, B)
                pred_indices = pred_indices.permute(1, 0).cpu().numpy() # Shape: (B, T)
                
                for i in range(len(val_texts)):
                    decoded = []
                    prev = -1
                    for idx in pred_indices[i]:
                        if idx != BLANK_INDEX and idx != prev:
                            if idx - 1 < len(ALPHABET):
                                decoded.append(ALPHABET[idx - 1])
                        prev = idx
                    
                    pred_str = "".join(decoded)
                    # Exact string match accuracy
                    if pred_str == val_texts[i]:
                        correct += 1
                    total += 1
        
        acc = (correct / total) * 100 if total > 0 else 0.0
        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {train_loss / len(train_loader):.4f}, Validation Accuracy: {acc:.2f}%")
        
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_model()
