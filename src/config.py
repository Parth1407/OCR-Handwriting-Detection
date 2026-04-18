import string

# Model & Data Configuration
IMAGE_WIDTH = 128
IMAGE_HEIGHT = 32

# Characters mapping (CTCLoss requires 0 to be blank, so we add 1 to all character indices or reserve 0)
# We will use lowercase, uppercase, digits, and some punctuation
ALPHABET = string.ascii_letters + string.digits + " !\"#&'()*+,-./:;?_"
NUM_CLASSES = len(ALPHABET) + 1  # +1 for blank token at index 0 in CTC
BLANK_INDEX = 0

BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-3

# Paths
DATA_DIR = "./data"
MODEL_SAVE_PATH = "./models/crnn_model.pth"
WORDS_TXT = f"{DATA_DIR}/words.txt"
IMAGES_DIR = f"{DATA_DIR}/images"

def encode_text(text):
    """
    Encode character into integer IDs
    """
    encoded = []
    for char in text:
        if char in ALPHABET:
            # We add 1 because 0 is reserved for the blank token
            encoded.append(ALPHABET.index(char) + 1)
        else:
            # Replace unknown chars with a space or default token
            encoded.append(ALPHABET.index(" ") + 1)
    return encoded

def decode_text(encoded):
    """
    Decode integer IDs to string
    """
    decoded = []
    for idx in encoded:
        if idx == 0:
            continue
        if idx - 1 < len(ALPHABET):
            decoded.append(ALPHABET[idx - 1])
    return "".join(decoded)
