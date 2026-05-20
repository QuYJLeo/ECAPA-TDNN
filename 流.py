import pyaudio
import threading
import queue
import numpy as np
import time
import array
import os
import torch
from exps.model import SPModel

temp = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def switch_wav_bytes(data: bytes):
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


def audio_capture_thread(sec=None):
    """
    Audio capture thread function for real-time audio streaming.
    
    Continuously captures audio from microphone and puts it into a global queue.
    
    Args:
        sec (float): Duration of each audio chunk in seconds.
    """
    p = pyaudio.PyAudio()
    CHUNK = int(16000 * sec)  # Size of each data chunk
    FORMAT = pyaudio.paInt16  # 16-bit PCM format
    CHANNELS = 1  # Number of channels (1 or 2)
    RATE = 16000  # Sample rate (16000 Hz)

    # Open audio stream
    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=RATE,
                    input=True,
                    frames_per_buffer=CHUNK)   # Size of each data chunk

    print("Start recording...")
    try:
        while True:
            # Read data from audio stream
            audio_data = stream.read(CHUNK)
            # Put data into queue
            audio_queue.put(audio_data)
    except KeyboardInterrupt:
        print("Stop recording...")

    # Close audio stream
    stream.stop_stream()
    stream.close()
    p.terminate()

def get_score(test_embedding, enroll_embedding):
    """
    Compute similarity score between test and enrollment embeddings.
    
    Args:
        test_embedding (list): List containing two test embeddings.
        enroll_embedding (list): List containing two enrollment embeddings.
        
    Returns:
        float: Average similarity score between 0 and 1 (higher means more similar).
    """
    embedding_11, embedding_12 = test_embedding
    embedding_21, embedding_22 = enroll_embedding
    # Compute the scores
    score_1 = torch.mean(torch.matmul(embedding_11, embedding_21.T))  # higher is positive
    score_2 = torch.mean(torch.matmul(embedding_12, embedding_22.T))
    score = (score_1 + score_2) / 2
    score = round(float(score.detach().cpu().numpy()), 4)
    return score


if __name__ == "__main__":
    audio_queue = queue.Queue(maxsize=10)

    sp = SPModel()
    sp.eval()

    """
        采样时间 sec : 秒(s)
        判断阈值 thresd: 0.1 (default) 超过0.1即为同一人说话
    """
    sec = 1
    thresd = 0.3



    # 文件夹注册 对比语音列表成员
    enroll_embedding = {}
    for identity in os.listdir(temp):
        enroll_embedding[identity.split('.')[0]] = sp.encoder(os.path.join(temp, identity))  # TDNN

    print("对比语音列表成员: ", list(enroll_embedding.keys()))


    def process_audio():
        global final_result
        global is_final
        while True:
            if not audio_queue.empty():
                audio = audio_queue.get()
                audio_ndarray = switch_wav_bytes(audio)

                test_embedding = sp.encoder(audio_ndarray)
                scores = {}
                for enroll_key in enroll_embedding.keys():
                    scores[enroll_key] = get_score(test_embedding, enroll_embedding[enroll_key])
                key_name = max(scores, key=scores.get)
                print('time: ', time.time())
                sc = scores[key_name]
                if sc >= thresd:
                    print('\tSpeaker: ', key_name, sc)
                else:
                    print('\tUnknown')


            else:
                time.sleep(0.1)



    read_thread = threading.Thread(target=audio_capture_thread,
                                   kwargs={'sec': sec},
                                   daemon=True)
    read_thread.start()

    process_audio()
