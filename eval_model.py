import torch
from torch.utils.data import DataLoader
from src.config import *
from src.dataset import parse_iam_words, HandwritingDataset, collate_fn
from src.model import CRNN

def evaluate():
    print("Loading test data...")
    data_list = parse_iam_words(WORDS_TXT, IMAGES_DIR)
    
    split_idx = int(len(data_list) * 0.8)
    val_data = data_list[split_idx:]
    
    val_dataset = HandwritingDataset(val_data, width=IMAGE_WIDTH, height=IMAGE_HEIGHT)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model = CRNN(num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    model.to(device)
    model.eval()
    
    correct = 0
    total = 0
    
    print("Evaluating...")
    with torch.no_grad():
        for val_images, val_texts in val_loader:
            val_images = val_images.to(device)
            val_outputs = model(val_images)
            
            pred_indices = val_outputs.argmax(dim=2)
            pred_indices = pred_indices.permute(1, 0).cpu().numpy()
            
            for i in range(len(val_texts)):
                decoded = []
                prev = -1
                for idx in pred_indices[i]:
                    if idx != BLANK_INDEX and idx != prev:
                        if idx - 1 < len(ALPHABET):
                            decoded.append(ALPHABET[idx - 1])
                    prev = idx
                
                pred_str = "".join(decoded)
                if pred_str == val_texts[i]:
                    correct += 1
                total += 1

    acc = (correct / total) * 100 if total > 0 else 0.0
    print(f"Final Validation Accuracy (Exact String Match): {acc:.2f}%")

if __name__ == "__main__":
    evaluate()
