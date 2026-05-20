import numpy as np
import array
import soundfile
import torch
import torch.nn as nn
import torch.nn.functional as F

from exps.tdnn import TDNN


def get_device():
    """
    Get the available device for PyTorch computation.
    
    Returns:
        torch.device: The device to use for computation (currently CPU only).
    """
    # if torch.cuda.is_available():
    #     device = torch.device('cuda')
    # else:
    #     device = torch.device('cpu')

    device = torch.device('cpu')
    return device




class SPModel(nn.Module):
    """
    Speaker recognition model based on ECAPA-TDNN architecture.
    
    This model loads a pre-trained ECAPA-TDNN speaker encoder and provides
    methods to extract speaker embeddings from audio files or raw audio data.
    
    Args:
        C (int): Number of channels in the TDNN encoder. Default is 1024.
    """
    def __init__(self, C=1024):
        super(SPModel, self).__init__()

        self.device = get_device()
        self.speaker_encoder = TDNN(C=C)   # ECAPA-TDNN audio encoder
        self.load_parameters()
        self.speaker_encoder = self.speaker_encoder.to(self.device)
        self.speaker_encoder.eval()

    def switch_wav_bytes(self, data: bytes):
        """
        Convert raw WAV bytes to normalized float array.
        
        Args:
            data (bytes): Raw audio data in WAV format (16-bit PCM).
            
        Returns:
            np.ndarray: Normalized audio array with values in range [-1, 1].
        """
        # shortArray each element is 16bit
        short_array = array.array("h")
        short_array.frombytes(data)
        data = np.array(short_array, dtype="float16") / (1 << 15)
        return data

    def load_parameters(self):
        """
        Load pre-trained model parameters from the checkpoint file.
        """
        self_state = self.state_dict()
        loaded_state = torch.load('exps/model.pth', weights_only=False) # , map_location='cpu'
        for name, param in loaded_state.items():
            self_state[name].copy_(param)


    def encoder(self, file):
        """
        Extract speaker embeddings from audio data.
        
        Supports multiple input types: file path, numpy array, or raw bytes.
        
        Args:
            file (str, np.ndarray, or bytes): Input audio data.
            
        Returns:
            list: List containing two embeddings:
                - embedding_1: Embedding from full utterance
                - embedding_2: Embedding from sliced segments
                
        Raises:
            TypeError: If input type is not supported.
        """
        if isinstance(file, str):
            audio, samplerate = soundfile.read(file)  # Read audio data
        elif isinstance(file, np.ndarray):
            audio = file
        elif isinstance(file, bytes):
            audio = self.switch_wav_bytes(file)
        else:
            raise TypeError('file must be str, np.ndarray or bytes')

        # print(audio.shape)
        # Full utterance
        data_1 = torch.FloatTensor(np.stack([audio], axis=0))
        data_1 = data_1.to(self.device)

        # Split utterance matrix
        max_audio = 300 * 160 + 240  # 48240
        # max_audio = 5000
        # pad
        if audio.shape[0] <= max_audio:
            shortage = max_audio - audio.shape[0]
            audio = np.pad(audio, (0, shortage), 'wrap')

        feats = []
        startframe = np.linspace(0, audio.shape[0] - max_audio, num=5)  # Uniformly slice into num segments
        # print('slice: ', startframe)
        for asf in startframe:
            feats.append(audio[int(asf):int(asf) + max_audio])
        feats = np.stack(feats, axis=0).astype(np.float)  # (num, 48240)
        data_2 = torch.FloatTensor(feats)
        data_2 = data_2.to(self.device)
        # Speaker embeddings
        with torch.no_grad():
            embedding_1 = self.speaker_encoder.forward(data_1, aug=False)  # Original audio encoding
            embedding_1 = F.normalize(embedding_1, p=2, dim=1)
            embedding_2 = self.speaker_encoder.forward(data_2, aug=False)  # Sliced segments encoding
            embedding_2 = F.normalize(embedding_2, p=2, dim=1)

        return [embedding_1, embedding_2]

