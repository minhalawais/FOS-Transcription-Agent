"""
FOS Transcription - Speaker Diarizer
Production-grade speaker diarization using PyAnnote
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from pathlib import Path

import torch
from loguru import logger

# Import will fail if pyannote not installed
try:
    from pyannote.audio import Pipeline
    from pyannote.audio.pipelines.utils.hook import ProgressHook
    PYANNOTE_AVAILABLE = True
except ImportError:
    PYANNOTE_AVAILABLE = False
    logger.warning("PyAnnote not installed. Diarization will be disabled.")


@dataclass
class SpeakerSegment:
    """A segment of speech from a specific speaker."""
    start: float
    end: float
    speaker: str  # Original label (SPEAKER_00, SPEAKER_01, etc.)
    duration: float = 0.0
    
    def __post_init__(self):
        self.duration = self.end - self.start


@dataclass 
class DiarizedSegment:
    """Transcript segment with speaker identification."""
    start: float
    end: float
    speaker: str  # Labeled as AGENT or WORKER
    text: str
    confidence: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "start": self.start,
            "end": self.end,
            "speaker": self.speaker,
            "text": self.text,
            "confidence": self.confidence
        }


class Diarizer:
    """
    Production-grade speaker diarization using PyAnnote Audio 3.1.
    
    Features:
    - Automatic speaker detection
    - Smart Agent/Worker labeling based on conversation patterns
    - GPU acceleration with CPU fallback
    - Segment merging with transcripts
    """
    
    MODEL_NAME = "pyannote/speaker-diarization-3.1"
    
    def __init__(
        self,
        hf_token: str,
        device: Optional[str] = None,
        num_speakers: int = 2  # Agent + Worker
    ):
        """
        Initialize the diarizer.
        
        Args:
            hf_token: HuggingFace access token
            device: "cuda" or "cpu" (auto-detect if None)
            num_speakers: Expected number of speakers
        """
        if not PYANNOTE_AVAILABLE:
            raise ImportError(
                "PyAnnote Audio is not installed. "
                "Install with: pip install pyannote.audio"
            )
        
        if not hf_token:
            raise ValueError(
                "HuggingFace token is required. "
                "Get one at: https://huggingface.co/settings/tokens"
            )
        
        self.num_speakers = num_speakers
        self.hf_token = hf_token
        
        # Auto-detect device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.device = device
        
        logger.info(f"Loading PyAnnote diarization model on {device}...")
        
        try:
            self.pipeline = Pipeline.from_pretrained(
                self.MODEL_NAME,
                use_auth_token=hf_token
            )
            
            if device == "cuda" and torch.cuda.is_available():
                self.pipeline.to(torch.device("cuda"))
                logger.info("PyAnnote loaded on GPU")
            else:
                logger.info("PyAnnote loaded on CPU")
                
        except Exception as e:
            logger.error(f"Failed to load PyAnnote model: {e}")
            raise
    
    def diarize(
        self,
        audio_path: str,
        num_speakers: Optional[int] = None
    ) -> Tuple[List[SpeakerSegment], Dict[str, float]]:
        """
        Perform speaker diarization on audio file.
        
        Args:
            audio_path: Path to audio file (WAV format preferred)
            num_speakers: Override default number of speakers
            
        Returns:
            Tuple of (speaker_segments, speaker_stats)
        """
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        logger.info(f"Diarizing audio: {path.name}")
        
        speakers = num_speakers or self.num_speakers
        
        # Run diarization
        diarization = self.pipeline(
            str(path),
            num_speakers=speakers
        )
        
        # Extract segments
        segments: List[SpeakerSegment] = []
        speaker_durations: Dict[str, float] = {}
        
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            seg = SpeakerSegment(
                start=turn.start,
                end=turn.end,
                speaker=speaker
            )
            segments.append(seg)
            
            # Track total speaking time per speaker
            speaker_durations[speaker] = (
                speaker_durations.get(speaker, 0) + seg.duration
            )
        
        logger.info(
            f"Diarization complete: {len(segments)} segments, "
            f"{len(speaker_durations)} speakers detected"
        )
        
        for speaker, duration in speaker_durations.items():
            logger.debug(f"  {speaker}: {duration:.1f}s")
        
        return segments, speaker_durations
    
    def label_speakers(
        self,
        speaker_segments: List[SpeakerSegment],
        speaker_durations: Dict[str, float]
    ) -> Dict[str, str]:
        """
        Map speaker IDs to AGENT/WORKER labels.
        
        Logic:
        - WORKER typically talks more (explaining complaint)
        - AGENT talks first (greeting)
        - If unclear, use duration as primary factor
        
        Args:
            speaker_segments: List of speaker segments
            speaker_durations: Dict of speaker -> total duration
            
        Returns:
            Dict mapping speaker ID to label
        """
        if len(speaker_durations) < 2:
            # Only one speaker detected
            logger.warning("Only one speaker detected, labeling as WORKER")
            return {list(speaker_durations.keys())[0]: "WORKER"}
        
        # Find who speaks first
        first_speaker = None
        if speaker_segments:
            first_speaker = speaker_segments[0].speaker
        
        # Find who speaks most (usually WORKER explaining complaint)
        sorted_by_duration = sorted(
            speaker_durations.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        most_speaking = sorted_by_duration[0][0]
        
        # Heuristics:
        # 1. The one who talks MORE is usually WORKER (explaining complaint)
        # 2. AGENT usually speaks first with greeting
        
        label_map = {}
        
        # Worker is typically the one who speaks more
        worker_speaker = most_speaking
        
        # All other speakers are considered AGENT
        for speaker in speaker_durations.keys():
            if speaker == worker_speaker:
                label_map[speaker] = "WORKER"
            else:
                label_map[speaker] = "AGENT"
        
        logger.info(f"Speaker labels: {label_map}")
        
        return label_map
    
    def merge_with_transcript(
        self,
        transcript_segments: List,  # TranscriptSegment from transcriber
        speaker_segments: List[SpeakerSegment],
        speaker_labels: Dict[str, str]
    ) -> List[DiarizedSegment]:
        """
        Merge transcript segments with speaker labels.
        
        Assigns each transcript segment to the speaker who was
        most active during that time window.
        
        Args:
            transcript_segments: List of TranscriptSegment from transcriber
            speaker_segments: List of SpeakerSegment from diarization
            speaker_labels: Dict mapping speaker ID to AGENT/WORKER
            
        Returns:
            List of DiarizedSegment with speaker labels
        """
        result: List[DiarizedSegment] = []
        
        for trans_seg in transcript_segments:
            # Find the speaker at this time
            speaker = self._get_speaker_at_time(
                speaker_segments,
                trans_seg.start,
                trans_seg.end
            )
            
            # Map to label
            label = speaker_labels.get(speaker, "UNKNOWN")
            
            # Get confidence if available
            confidence = getattr(trans_seg, 'confidence', 0.0)
            
            result.append(DiarizedSegment(
                start=trans_seg.start,
                end=trans_seg.end,
                speaker=label,
                text=trans_seg.text,
                confidence=confidence
            ))
        
        return result
    
    def _get_speaker_at_time(
        self,
        segments: List[SpeakerSegment],
        start: float,
        end: float
    ) -> str:
        """
        Find which speaker was most active during a time window.
        
        Uses overlap duration to handle edge cases.
        """
        speaker_overlap: Dict[str, float] = {}
        
        for seg in segments:
            # Calculate overlap
            overlap_start = max(seg.start, start)
            overlap_end = min(seg.end, end)
            overlap = max(0, overlap_end - overlap_start)
            
            if overlap > 0:
                speaker_overlap[seg.speaker] = (
                    speaker_overlap.get(seg.speaker, 0) + overlap
                )
        
        if not speaker_overlap:
            return "UNKNOWN"
        
        # Return speaker with most overlap
        return max(speaker_overlap.items(), key=lambda x: x[1])[0]
    
    def format_diarized_transcript(
        self,
        segments: List[DiarizedSegment],
        include_timestamps: bool = False
    ) -> str:
        """
        Format diarized transcript as readable text.
        
        Args:
            segments: List of DiarizedSegment
            include_timestamps: Include start/end times
            
        Returns:
            Formatted string
        """
        lines = []
        current_speaker = None
        current_text_parts = []
        
        for seg in segments:
            if seg.speaker != current_speaker:
                # Save previous speaker's text
                if current_speaker and current_text_parts:
                    lines.append(f"[{current_speaker}]: {' '.join(current_text_parts)}")
                
                # Start new speaker
                current_speaker = seg.speaker
                current_text_parts = [seg.text]
            else:
                # Same speaker, add text
                current_text_parts.append(seg.text)
        
        # Don't forget the last speaker
        if current_speaker and current_text_parts:
            lines.append(f"[{current_speaker}]: {' '.join(current_text_parts)}")
        
        return "\n\n".join(lines)
