"""
FOS Transcription - Faster-Whisper Transcriber
Production-grade speech-to-text for Urdu calls
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Iterator
from pathlib import Path

from faster_whisper import WhisperModel
from loguru import logger


@dataclass
class WordInfo:
    """Word-level transcription info."""
    word: str
    start: float
    end: float
    probability: float


@dataclass
class TranscriptSegment:
    """A segment of transcribed speech with timestamps."""
    start: float
    end: float
    text: str
    confidence: float = 0.0
    words: List[WordInfo] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "confidence": self.confidence
        }


class Transcriber:
    """
    Production-grade speech-to-text using Faster-Whisper.
    
    Features:
    - Optimized for Urdu language
    - Word-level timestamps
    - Voice activity detection (VAD)
    - GPU acceleration with fallback to CPU
    """
    
    SUPPORTED_MODELS = ["tiny", "base", "small", "medium", "large-v2", "large-v3"]
    
    def __init__(
        self,
        model_size: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "float16",
        model_cache_dir: Optional[str] = None
    ):
        """
        Initialize the transcriber.
        
        Args:
            model_size: Whisper model size
            device: "cuda" or "cpu"
            compute_type: "float16", "int8", or "float32"
            model_cache_dir: Directory to cache models
        """
        if model_size not in self.SUPPORTED_MODELS:
            raise ValueError(f"Model must be one of: {self.SUPPORTED_MODELS}")
        
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        
        logger.info(
            f"Loading Whisper model: {model_size} on {device} ({compute_type})"
        )
        
        # Handle GPU availability
        try:
            self.model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                download_root=model_cache_dir
            )
            logger.info(f"Model loaded successfully on {device}")
        except Exception as e:
            if device == "cuda":
                logger.warning(f"GPU loading failed ({e}), falling back to CPU")
                self.device = "cpu"
                self.compute_type = "int8"  # More efficient for CPU
                self.model = WhisperModel(
                    model_size,
                    device="cpu",
                    compute_type="int8",
                    download_root=model_cache_dir
                )
                logger.info("Model loaded on CPU with int8 quantization")
            else:
                raise
    
    def transcribe(
        self,
        audio: np.ndarray | str,
        language: str = "ur",
        task: str = "transcribe",
        enable_vad: bool = True,
        beam_size: int = 5,
        best_of: int = 5,
        temperature: float = 0.0
    ) -> List[TranscriptSegment]:
        """
        Transcribe audio to text.
        
        Args:
            audio: Audio as numpy array or file path
            language: Language code ("ur" for Urdu, "en" for English)
            task: "transcribe" or "translate" (to English)
            enable_vad: Use voice activity detection to skip silence
            beam_size: Beam search width
            best_of: Number of candidates to consider
            temperature: Sampling temperature (0 for deterministic)
            
        Returns:
            List of TranscriptSegment objects
        """
        logger.info(f"Starting transcription (language={language}, vad={enable_vad})")
        
        vad_params = None
        if enable_vad:
            vad_params = dict(
                min_silence_duration_ms=500,
                speech_pad_ms=200
            )
        
        segments_generator, info = self.model.transcribe(
            audio,
            language=language,
            task=task,
            beam_size=beam_size,
            best_of=best_of,
            temperature=temperature,
            word_timestamps=True,
            vad_filter=enable_vad,
            vad_parameters=vad_params,
            condition_on_previous_text=True,
            initial_prompt="یہ ایک شکایت ہے۔"  # "This is a complaint" in Urdu
        )
        
        logger.debug(
            f"Detected language: {info.language} "
            f"(probability: {info.language_probability:.2f})"
        )
        
        # Process segments
        results: List[TranscriptSegment] = []
        
        for segment in segments_generator:
            # Extract word-level info if available
            words = []
            if segment.words:
                for word in segment.words:
                    words.append(WordInfo(
                        word=word.word,
                        start=word.start,
                        end=word.end,
                        probability=word.probability
                    ))
            
            # Calculate average confidence from words
            confidence = 0.0
            if words:
                confidence = sum(w.probability for w in words) / len(words)
            
            results.append(TranscriptSegment(
                start=segment.start,
                end=segment.end,
                text=segment.text.strip(),
                confidence=confidence,
                words=words
            ))
        
        logger.info(f"Transcription complete: {len(results)} segments")
        
        return results
    
    def transcribe_file(
        self,
        audio_path: str,
        **kwargs
    ) -> List[TranscriptSegment]:
        """
        Transcribe an audio file.
        
        Args:
            audio_path: Path to audio file
            **kwargs: Additional arguments for transcribe()
            
        Returns:
            List of TranscriptSegment objects
        """
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        return self.transcribe(str(path), **kwargs)
    
    def get_full_text(self, segments: List[TranscriptSegment]) -> str:
        """Combine all segments into single text."""
        return " ".join(seg.text for seg in segments if seg.text)
    
    def get_timestamps_text(
        self, 
        segments: List[TranscriptSegment],
        format: str = "srt"
    ) -> str:
        """
        Format segments with timestamps.
        
        Args:
            segments: List of transcript segments
            format: "srt" or "vtt"
            
        Returns:
            Formatted string with timestamps
        """
        lines = []
        
        for i, seg in enumerate(segments, 1):
            if format == "srt":
                start = self._format_time_srt(seg.start)
                end = self._format_time_srt(seg.end)
                lines.append(f"{i}")
                lines.append(f"{start} --> {end}")
                lines.append(seg.text)
                lines.append("")
            else:  # vtt
                start = self._format_time_vtt(seg.start)
                end = self._format_time_vtt(seg.end)
                lines.append(f"{start} --> {end}")
                lines.append(seg.text)
                lines.append("")
        
        return "\n".join(lines)
    
    @staticmethod
    def _format_time_srt(seconds: float) -> str:
        """Format seconds to SRT timestamp."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    @staticmethod
    def _format_time_vtt(seconds: float) -> str:
        """Format seconds to VTT timestamp."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
