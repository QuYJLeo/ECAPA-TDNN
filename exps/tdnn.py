import math
import torch
import torchaudio

import torch.nn as nn
import torch.nn.functional as F


class SEModule(nn.Module):
    """
    Squeeze-and-Excitation module for channel-wise attention.
    
    This module adaptively recalibrates channel-wise feature responses
    by explicitly modeling interdependencies between channels.
    
    Args:
        channels (int): Number of input channels.
        bottleneck (int): Number of channels in the bottleneck layer. Default is 128.
    """
    def __init__(self, channels, bottleneck=128):
        super(SEModule, self).__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, bottleneck, kernel_size=1, padding=0),
            nn.ReLU(),
            # nn.BatchNorm1d(bottleneck), # I remove this layer
            nn.Conv1d(bottleneck, channels, kernel_size=1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, input):
        """
        Forward pass of the SE module.
        
        Args:
            input (torch.Tensor): Input tensor of shape (batch, channels, time).
            
        Returns:
            torch.Tensor: Output tensor with channel-wise attention applied.
        """
        x = self.se(input)
        return input * x


class Bottle2neck(nn.Module):
    """
    Bottle2neck block combining Res2Net architecture with Squeeze-and-Excitation.
    
    This block implements a multi-scale feature extraction approach with 
    channel-wise attention mechanism.
    
    Args:
        inplanes (int): Number of input channels.
        planes (int): Number of output channels.
        kernel_size (int): Size of the convolution kernel.
        dilation (int): Dilation rate for dilated convolution.
        scale (int): Number of branches in the Res2Net block. Default is 8.
    """
    def __init__(self, inplanes, planes, kernel_size=None, dilation=None, scale=8):
        super(Bottle2neck, self).__init__()
        width = int(math.floor(planes / scale))
        self.conv1 = nn.Conv1d(inplanes, width * scale, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(width * scale)
        self.nums = scale - 1
        convs = []
        bns = []
        num_pad = math.floor(kernel_size / 2) * dilation
        for i in range(self.nums):
            convs.append(nn.Conv1d(width, width, kernel_size=kernel_size, dilation=dilation, padding=num_pad))
            bns.append(nn.BatchNorm1d(width))
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)
        self.conv3 = nn.Conv1d(width * scale, planes, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU()
        self.width = width
        self.se = SEModule(planes)

    def forward(self, x):
        """
        Forward pass of the Bottle2neck block.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch, channels, time).
            
        Returns:
            torch.Tensor: Output tensor after applying Res2Net and SE operations.
        """
        residual = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.bn1(out)

        spx = torch.split(out, self.width, 1)
        for i in range(self.nums):
            if i == 0:
                sp = spx[i]
            else:
                sp = sp + spx[i]
            sp = self.convs[i](sp)
            sp = self.relu(sp)
            sp = self.bns[i](sp)
            if i == 0:
                out = sp
            else:
                out = torch.cat((out, sp), 1)
        out = torch.cat((out, spx[self.nums]), 1)

        out = self.conv3(out)
        out = self.relu(out)
        out = self.bn3(out)

        # TDNN: step1: Res2Net Block + SE block
        out = self.se(out)
        out += residual
        return out


class PreEmphasis(torch.nn.Module):
    """
    Pre-emphasis filter for audio signals.
    
    Applies a first-order high-pass filter to emphasize high frequencies,
    which is a common preprocessing step in speech processing.
    
    Args:
        coef (float): Pre-emphasis coefficient. Default is 0.97.
    """
    def __init__(self, coef: float = 0.97):
        super().__init__()
        self.coef = coef
        self.register_buffer('flipped_filter', torch.FloatTensor([-self.coef, 1.]).unsqueeze(0).unsqueeze(0))

    def forward(self, input: torch.tensor) -> torch.tensor:
        """
        Apply pre-emphasis filter to input tensor.
        
        Args:
            input (torch.Tensor): Input audio tensor.
            
        Returns:
            torch.Tensor: Filtered audio tensor.
        """
        input = input.unsqueeze(1)
        input = F.pad(input, (1, 0), 'reflect')
        return F.conv1d(input, self.flipped_filter).squeeze(1)


class FbankAug(nn.Module):
    """
    Spectrogram augmentation module for frequency and time masking.
    
    Implements SpecAugment technique for data augmentation on spectrogram features.
    
    Args:
        freq_mask_width (tuple): Range of mask widths for frequency masking.
        time_mask_width (tuple): Range of mask widths for time masking.
    """
    def __init__(self, freq_mask_width=(0, 8), time_mask_width=(0, 10)):
        self.time_mask_width = time_mask_width
        self.freq_mask_width = freq_mask_width
        super().__init__()

    def mask_along_axis(self, x, dim):
        """
        Apply masking along a specified axis (frequency or time).
        
        Args:
            x (torch.Tensor): Input spectrogram tensor.
            dim (int): Axis to apply mask (1 for frequency, 2 for time).
            
        Returns:
            torch.Tensor: Masked spectrogram tensor.
        """
        original_size = x.shape
        batch, fea, time = x.shape
        if dim == 1:
            D = fea
            width_range = self.freq_mask_width
        else:
            D = time
            width_range = self.time_mask_width

        mask_len = torch.randint(width_range[0], width_range[1], (batch, 1), device=x.device).unsqueeze(2)
        mask_pos = torch.randint(0, max(1, D - mask_len.max()), (batch, 1), device=x.device).unsqueeze(2)
        arange = torch.arange(D, device=x.device).view(1, 1, -1)
        mask = (mask_pos <= arange) * (arange < (mask_pos + mask_len))
        mask = mask.any(dim=1)

        if dim == 1:
            mask = mask.unsqueeze(2)
        else:
            mask = mask.unsqueeze(1)

        x = x.masked_fill_(mask, 0.0)
        return x.view(*original_size)

    def forward(self, x):
        """
        Apply both time and frequency masking to input spectrogram.
        
        Args:
            x (torch.Tensor): Input spectrogram tensor.
            
        Returns:
            torch.Tensor: Augmented spectrogram tensor.
        """
        x = self.mask_along_axis(x, dim=2)
        x = self.mask_along_axis(x, dim=1)
        return x


class TDNN(nn.Module):
    """
    ECAPA-TDNN speaker recognition model.
    
    This model implements the ECAPA-TDNN architecture for speaker verification,
    combining time-delay neural networks with attention mechanisms to extract
    discriminative speaker embeddings.
    
    Args:
        C (int): Number of channels in the Bottle2neck blocks.
    """
    def __init__(self, C):
        super(TDNN, self).__init__()

        # Feature extraction
        self.torchfbank = torch.nn.Sequential(
            PreEmphasis(),  # Apply 1D convolution to audio
            # Create Mel spectrogram using Short-Time Fourier Transform (STFT)
            torchaudio.transforms.MelSpectrogram(sample_rate=16000,
                                                 n_fft=512,
                                                 win_length=400,  # Window size
                                                 hop_length=160,  # STFT hop length
                                                 f_min=20,  # Minimum frequency
                                                 f_max=7600,  # Maximum frequency
                                                 window_fn=torch.hamming_window,  # Hamming window
                                                 n_mels=80  # Number of Mel filterbanks
                                                 ),
        )

        self.specaug = FbankAug()  # Spec augmentation - add mask to spectrogram
        self.conv1 = nn.Conv1d(80, C, kernel_size=5, stride=1, padding=2)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm1d(C)
        self.layer1 = Bottle2neck(C, C, kernel_size=3, dilation=2, scale=8)
        self.layer2 = Bottle2neck(C, C, kernel_size=3, dilation=3, scale=8)
        self.layer3 = Bottle2neck(C, C, kernel_size=3, dilation=4, scale=8)
        # I fixed the shape of the output from MFA layer, that is close to the setting from ECAPA paper.
        self.layer4 = nn.Conv1d(3 * C, 1536, kernel_size=1)
        self.attention = nn.Sequential(
            nn.Conv1d(4608, 256, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Tanh(),  # I add this layer
            nn.Conv1d(256, 1536, kernel_size=1),
            nn.Softmax(dim=2),
        )
        self.bn5 = nn.BatchNorm1d(3072)
        self.fc6 = nn.Linear(3072, 192)
        self.bn6 = nn.BatchNorm1d(192)

    def forward(self, x, aug):
        """
        Forward pass of the ECAPA-TDNN model.
        
        Args:
            x (torch.Tensor): Input audio waveform tensor.
            aug (bool): Whether to apply SpecAugment data augmentation.
            
        Returns:
            torch.Tensor: Speaker embedding of shape (batch, 192).
        """
        with torch.no_grad():
            # TDNN: step1: Feature extraction
            x = self.torchfbank(x) + 1e-6
            x = x.log()
            # print('mel: ', x.shape)
            x = x - torch.mean(x, dim=-1, keepdim=True)
            if aug == True:  # Data augmentation
                x = self.specaug(x)

        x = self.conv1(x)
        x = self.relu(x)
        x = self.bn1(x)

        # TDNN: step2: Multi-layer aggregation with dilation=2
        x1 = self.layer1(x)
        x2 = self.layer2(x + x1)
        x3 = self.layer3(x + x1 + x2)
        x = self.layer4(torch.cat((x1, x2, x3), dim=1))
        x = self.relu(x)

        t = x.size()[-1]

        global_x = torch.cat((x,
                              torch.mean(x, dim=2, keepdim=True).repeat(1, 1, t),
                              torch.sqrt(torch.var(x, dim=2, keepdim=True).clamp(min=1e-4)).repeat(1, 1, t)
                              ),

                             dim=1)

        # TDNN: step3: Attention mechanism
        w = self.attention(global_x)

        mu = torch.sum(x * w, dim=2)
        sg = torch.sqrt((torch.sum((x ** 2) * w, dim=2) - mu ** 2).clamp(min=1e-4))

        x = torch.cat((mu, sg), 1)
        x = self.bn5(x)
        x = self.fc6(x)
        x = self.bn6(x)

        return x
