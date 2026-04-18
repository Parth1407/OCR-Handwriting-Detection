import torch
import torch.nn as nn
import torch.nn.functional as F

class CRNN(nn.Module):
    def __init__(self, num_classes, hidden_size=256):
        super(CRNN, self).__init__()
        
        # CNN component: takes input of shape (B, 1, 32, 128)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2), # 16 x 64
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2), # 8 x 32
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d((2, 2), (2, 1), (0, 1)), # 4 x 33
            
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d((2, 2), (2, 1), (0, 1)), # 2 x 34
            
            nn.Conv2d(512, 512, kernel_size=2, padding=0), # 1 x 33
            nn.BatchNorm2d(512),
            nn.ReLU(True)
        )
        
        # RNN component: sequence length comes from the width dimension 
        self.rnn = nn.LSTM(512, hidden_size, bidirectional=True, num_layers=2, batch_first=True)
        
        # Fully connected mapping to classes
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        
    def forward(self, x):
        # x is (B, 1, 32, 128)
        conv_out = self.cnn(x)
        
        # conv_out is (B, C=512, H=1, W=33)
        b, c, h, w = conv_out.size()
        
        # Reshape for RNN: (B, W, C * H) -> (B, 33, 512)
        conv_out = conv_out.squeeze(2).permute(0, 2, 1)
        
        # rnn_out: (B, seq_len, 2 * hidden_size)
        rnn_out, _ = self.rnn(conv_out)
        
        # output: (B, seq_len, num_classes)
        output = self.fc(rnn_out)
        
        # Note: PyTorch CTCLoss takes log probabilities with shape (T, B, C) where T is seq length
        output = F.log_softmax(output, dim=2)
        output = output.permute(1, 0, 2)
        
        return output
