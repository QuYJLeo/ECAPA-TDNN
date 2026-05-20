import wave
import pyaudio
import os
temp = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


class AudioTest(object):
    """
    Audio recording and playback class for speaker enrollment.
    
    This class provides functionality to record audio from microphone and
    play back recorded WAV files. Used for enrolling speaker voices.
    """
    def __init__(self):
        """Initialize audio parameters and open input stream."""
        self.CHUNK = int(16000 * 1)
        self.CHANNELS = 1  # Number of channels (1 or 2)
        self.RATE = 16000  # Sample rate (16000 Hz)
        self.FORMAT = pyaudio.paInt16  # WAV format
        self.pya = pyaudio.PyAudio()
        self.I_stream = self.pya.open(
            format=self.FORMAT,
            channels=self.CHANNELS,
            rate=self.RATE,
            input=True,
            frames_per_buffer=self.CHUNK)

    def record(self, out_file='who.wav', rec_time=10):
        """
        Record audio from microphone and save to WAV file.
        
        Args:
            out_file (str): Output file name. Default is 'who.wav'.
            rec_time (int): Recording duration in seconds. Default is 10.
        """
        if out_file != 'who.wav':
            print('Sampling...', end='')
        else:
            print("Start recording...", end='')
        frames = []  # Audio stream buffer
        for i in range(0, int(self.RATE / self.CHUNK * rec_time)):
            data = self.I_stream.read(self.CHUNK)
            frames.append(data)

        if not out_file.endswith('.wav'):
            out_file += '.wav'
        wf = wave.open(os.path.join(temp, out_file), 'wb')
        wf.setnchannels(self.CHANNELS)
        wf.setsampwidth(pyaudio.PyAudio().get_sample_size(self.FORMAT))
        wf.setframerate(self.RATE)
        wf.writeframes(b''.join(frames))
        wf.close()
        print("Done!")

    def play(self, name='who.wav'):
        """
        Play back a WAV audio file.
        
        Args:
            name (str): Name of the WAV file to play. Default is 'who.wav'.
        """
        if not name.endswith('.wav'):
            name += '.wav'
        wf = wave.open(os.path.join(temp, name), 'rb')
        stream = pyaudio.PyAudio().open(format=self.FORMAT, channels=self.CHANNELS, rate=wf.getframerate(), output=True)

        data = wf.readframes(self.CHUNK)
        while data != b'':  # Play audio
            stream.write(data)
            data = wf.readframes(self.CHUNK)

        # Stop and close stream
        stream.stop_stream()
        stream.close()
        pyaudio.PyAudio().terminate()


if __name__ == '__main__':
    who = 'QYJ'
    at = AudioTest()
    at.record(out_file='{}.wav'.format(who), rec_time=8)
    at.play('{}.wav'.format(who))




