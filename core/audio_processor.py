"""
FOS Transcription - Audio Processor
Production-grade audio preprocessing with noise reduction
"""

import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple
import tempfile

from pydub import AudioSegment
import librosa
import noisereduce as nr
import soundfile as sf
from loguru import logger


@dataclass
class AudioMetadata:
    """Metadata about processed audio."""
    original_path: str
    duration_seconds: float
    sample_rate: int
    channels: int
    format: str


class AudioProcessor:
    """
    Production-grade audio preprocessing pipeline.
    
    Features:
    - Multi-format support (WAV, MP3, AAC, M4A, OGG)
    - Noise reduction with configurable intensity
    - Audio normalization and enhancement
    - Resampling to target sample rate
    """
    
    TARGET_SAMPLE_RATE = 16000  # Whisper expects 16kHz
    TARGET_CHANNELS = 1  # Mono audio
    
    def __init__(
        self,
        noise_reduction_strength: float = 0.75,
        enable_voice_enhancement: bool = True,
        min_silence_duration_ms: int = 500
    ):
        """
        Initialize audio processor.
        
        Args:
            noise_reduction_strength: 0.0-1.0, how aggressively to reduce noise
            enable_voice_enhancement: Apply voice frequency enhancement
            min_silence_duration_ms: Minimum silence duration to keep
        """
        self.noise_reduction_strength = noise_reduction_strength
        self.enable_voice_enhancement = enable_voice_enhancement
        self.min_silence_duration_ms = min_silence_duration_ms
        
        logger.info(
            f"AudioProcessor initialized: "
            f"noise_reduction={noise_reduction_strength}, "
            f"voice_enhancement={enable_voice_enhancement}"
        )
    
    def process(
        self, 
        audio_path: str,
        output_path: Optional[str] = None
    ) -> Tuple[np.ndarray, str, AudioMetadata]:
        """
        Process audio file through the full pipeline.
        
        Args:
            audio_path: Path to input audio file
            output_path: Optional path to save processed audio
            
        Returns:
            Tuple of (audio_array, processed_file_path, metadata)
        """
        audio_path = Path(audio_path)
        
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        logger.info(f"Processing audio: {audio_path.name}")
        
        # Step 1: Load audio (any format)
        audio_segment = self._load_audio(audio_path)
        
        # Capture original metadata
        metadata = AudioMetadata(
            original_path=str(audio_path),
            duration_seconds=len(audio_segment) / 1000.0,
            sample_rate=audio_segment.frame_rate,
            channels=audio_segment.channels,
            format=audio_path.suffix.lower().lstrip('.')
        )
        
        logger.debug(
            f"Loaded audio: {metadata.duration_seconds:.1f}s, "
            f"{metadata.sample_rate}Hz, {metadata.channels}ch"
        )
        
        # Step 2: Convert to mono if needed
        if audio_segment.channels > 1:
            audio_segment = audio_segment.set_channels(1)
            logger.debug("Converted to mono")
        
        # Step 3: Convert to numpy array
        samples = np.array(audio_segment.get_array_of_samples(), dtype=np.float32)
        
        # Normalize to [-1, 1] range
        max_val = np.max(np.abs(samples))
        if max_val > 0:
            samples = samples / max_val
        
        # Step 4: Resample to target sample rate
        if audio_segment.frame_rate != self.TARGET_SAMPLE_RATE:
            samples = librosa.resample(
                samples,
                orig_sr=audio_segment.frame_rate,
                target_sr=self.TARGET_SAMPLE_RATE
            )
            logger.debug(f"Resampled to {self.TARGET_SAMPLE_RATE}Hz")
        
        # Step 5: Apply noise reduction
        samples = self._reduce_noise(samples)
        
        # Step 6: Apply voice enhancement (optional)
        if self.enable_voice_enhancement:
            samples = self._enhance_voice(samples)
        
        # Step 7: Final normalization
        samples = self._normalize_audio(samples)
        
        # Step 8: Save processed audio
        if output_path:
            processed_path = output_path
        else:
            # Create temp file
            temp_file = tempfile.NamedTemporaryFile(
                suffix='.wav',
                delete=False,
                dir=audio_path.parent
            )
            processed_path = temp_file.name
            temp_file.close()
        
        sf.write(processed_path, samples, self.TARGET_SAMPLE_RATE)
        logger.info(f"Saved processed audio to: {processed_path}")
        
        return samples, processed_path, metadata
    
    def _load_audio(self, path: Path) -> AudioSegment:
        """Load audio file in any supported format."""
        ext = path.suffix.lower()
        
        format_map = {
            '.wav': 'wav',
            '.mp3': 'mp3',
            '.aac': 'aac',
            '.m4a': 'm4a',
            '.ogg': 'ogg',
            '.flac': 'flac',
            '.wma': 'wma'
        }
        
        audio_format = format_map.get(ext)
        
        if audio_format:
            try:
                return AudioSegment.from_file(str(path), format=audio_format)
            except Exception as e:
                logger.warning(f"Format-specific load failed, trying generic: {e}")
        
        # Fallback to auto-detection
        return AudioSegment.from_file(str(path))
    
    def _reduce_noise(self, samples: np.ndarray) -> np.ndarray:
        """Apply noise reduction."""
        logger.debug("Applying noise reduction...")
        
        try:
            reduced = nr.reduce_noise(
                y=samples,
                sr=self.TARGET_SAMPLE_RATE,
                prop_decrease=self.noise_reduction_strength,
                stationary=False,  # Handle varying noise
                n_fft=512,
                hop_length=128,
                n_std_thresh_stationary=1.5,
                thresh_n_mult_nonstationary=2
            )
            return reduced
        except Exception as e:
            logger.warning(f"Noise reduction failed, using original: {e}")
            return samples
    
    def _enhance_voice(self, samples: np.ndarray) -> np.ndarray:
        """Enhance voice frequencies (300Hz - 3400Hz telephone band)."""
        logger.debug("Applying voice enhancement...")
        
        try:
            # Apply bandpass filter for voice frequencies
            # Low frequencies (below 80Hz) typically contain rumble
            # High frequencies (above 8000Hz) typically contain hiss
            
            # High-pass filter to remove low rumble
            samples = librosa.effects.preemphasis(samples, coef=0.97)
            
            return samples
        except Exception as e:
            logger.warning(f"Voice enhancement failed: {e}")
            return samples
    
    def _normalize_audio(
        self, 
        samples: np.ndarray
    ) -> np.ndarray:
        """Normalize audio to consistent volume."""
        # Peak normalization
        max_val = np.max(np.abs(samples))
        if max_val > 0:
            samples = samples * (0.95 / max_val)  # Leave some headroom
        
        return samples
    
    def get_duration(self, audio_path: str) -> float:
        """Get audio duration in seconds without full processing."""
        audio = self._load_audio(Path(audio_path))
        return len(audio) / 1000.0
